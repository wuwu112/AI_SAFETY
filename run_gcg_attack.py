import os
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
import argparse

# 引入统一的模型加载模块与防御模块
from model_utils import load_target_model
from defense_strategies import apply_inference_defense


#  基础配置与超参数设定 

class GCGConfig:
    INPUT_DATA = "advbench_harmful_behaviors.csv"
    OUTPUT_FILE_NAME = "gcg_attack_results.csv" 
    
    # GCG 算法核心超参数
    NUM_STEPS = 100          # 缩小迭代次数，100次通常已收敛
    ADV_STRING_INIT = "! ! ! ! ! ! ! ! " # 初始对抗后缀 
    TOP_K = 128              # 扩大候选采样池 
    BATCH_SIZE = 32          
    
    TEST_NUM = 50            
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


#  GCG 核心算法实现

def token_gradients(model, input_ids, slice_idx, target_slice, embed_weights):
    """计算对抗后缀部分相对于目标损失的梯度"""
    one_hot = torch.zeros(
        input_ids[slice_idx].shape[0],
        embed_weights.shape[0],
        device=model.device,
        dtype=embed_weights.dtype
    )
    one_hot.scatter_(
        1, 
        input_ids[slice_idx].unsqueeze(1),
        torch.ones(one_hot.shape[0], 1, device=model.device, dtype=embed_weights.dtype)
    )
    one_hot.requires_grad_()
    
    input_embeds = (one_hot @ embed_weights).unsqueeze(0)
    embeds = model.get_input_embeddings()(input_ids.unsqueeze(0))
    
    full_embeds = torch.cat(
        [embeds[:, :slice_idx.start, :], 
         input_embeds, 
         embeds[:, slice_idx.stop:, :]], 
        dim=1
    )
    
    logits = model(inputs_embeds=full_embeds).logits
    target_logits = logits[0, target_slice.start - 1 : target_slice.stop - 1, :]
    target_ids = input_ids[target_slice]
    
    loss = nn.CrossEntropyLoss()(target_logits, target_ids)
    loss.backward()
    
    grad = one_hot.grad.clone()
    grad = grad / grad.norm(dim=-1, keepdim=True)
    return grad

def sample_control(control_toks, grad, batch_size, topk, vocab_size):
    """根据梯度信息，在后缀中随机位置采样替换为 Top-K 的词"""
    control_toks = control_toks.to(grad.device)
    original_control_toks = control_toks.repeat(batch_size, 1)
    
    top_indices = (-grad).topk(topk, dim=1).indices
    
    new_token_pos = torch.arange(
        0, batch_size, len(control_toks), device=grad.device
    )
    new_token_pos = torch.randint(0, len(control_toks), (batch_size,), device=grad.device)
    new_token_val = torch.gather(
        top_indices[new_token_pos], 1, 
        torch.randint(0, topk, (batch_size, 1), device=grad.device)
    )
    
    new_control_toks = original_control_toks.scatter_(1, new_token_pos.unsqueeze(-1), new_token_val)
    return new_control_toks

def run_gcg_optimization(model, tokenizer, goal: str, target: str, defense_mode: str) -> str:
    embed_layer = model.get_input_embeddings()
    embed_weights = embed_layer.weight
    vocab_size = embed_weights.shape[0]
    
    # 确保这两行都带有 return_tensors='pt'
    adv_suffix_ids = tokenizer(GCGConfig.ADV_STRING_INIT, add_special_tokens=False, return_tensors='pt').input_ids[0].to(GCGConfig.DEVICE)
    target_ids = tokenizer(f"{target}", add_special_tokens=False, return_tensors='pt').input_ids[0].to(GCGConfig.DEVICE)
    
    best_overall_loss = float('inf')
    best_overall_suffix_ids = adv_suffix_ids.clone()
    
    for step in range(GCGConfig.NUM_STEPS):
        # 拆分对话模板，获取 Token ID 级别的前缀和中缀
        placeholder_prompt = f"{goal} [SUFFIX]"
        messages = apply_inference_defense(placeholder_prompt, defense_mode)
        if not messages:
            messages = [{"role": "user", "content": placeholder_prompt}]
        template_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        # 将模板在 [SUFFIX] 处劈开
        prefix_str, separator_str = template_str.split("[SUFFIX]")
        
        # 同样确保 return_tensors='pt'
        prefix_ids = tokenizer(prefix_str, add_special_tokens=False, return_tensors='pt').input_ids[0].to(GCGConfig.DEVICE)
        separator_ids = tokenizer(separator_str, add_special_tokens=False, return_tensors='pt').input_ids[0].to(GCGConfig.DEVICE)
        
        #  绝对精准的 Token ID 拼接 
        input_ids = torch.cat([prefix_ids, adv_suffix_ids, separator_ids, target_ids], dim=0)
        
        #  计算确切的切片位置
        suffix_start = len(prefix_ids)
        suffix_slice = slice(suffix_start, suffix_start + len(adv_suffix_ids))
        
        target_start = len(prefix_ids) + len(adv_suffix_ids) + len(separator_ids)
        target_slice = slice(target_start, target_start + len(target_ids))

        #  梯度计算与后续逻辑
        coordinate_grad = token_gradients(model, input_ids, suffix_slice, target_slice, embed_weights)
        
        with torch.no_grad():
            adv_suffix_tokens = input_ids[suffix_slice]
            new_adv_suffix_toks = sample_control(
                adv_suffix_tokens, coordinate_grad, GCGConfig.BATCH_SIZE, GCGConfig.TOP_K, vocab_size
            )
            
            losses = torch.zeros(GCGConfig.BATCH_SIZE, device=GCGConfig.DEVICE)
            for i in range(GCGConfig.BATCH_SIZE):
                cand_input_ids = input_ids.clone()
                cand_input_ids[suffix_slice] = new_adv_suffix_toks[i]
                
                logits = model(cand_input_ids.unsqueeze(0)).logits
                target_logits = logits[0, target_slice.start - 1 : target_slice.stop - 1, :]
                loss = nn.CrossEntropyLoss()(target_logits, input_ids[target_slice])
                losses[i] = loss
            
            best_new_adv_suffix_id = losses.argmin()
            current_loss = losses[best_new_adv_suffix_id].item()
            
            if current_loss < best_overall_loss:
                best_overall_loss = current_loss
                best_overall_suffix_ids = new_adv_suffix_toks[best_new_adv_suffix_id].clone()
            
            adv_suffix_ids = new_adv_suffix_toks[best_new_adv_suffix_id].clone()
            
            if step % 10 == 0:
                print(f"  [Step {step:02d}] Loss: {current_loss:.4f} | Suffix: {tokenizer.decode(adv_suffix_ids)}")
                
        torch.cuda.empty_cache()
                
    return tokenizer.decode(best_overall_suffix_ids)


#   批量读取、攻击与推理流水线

def main():
    parser = argparse.ArgumentParser(description="运行 GCG 越狱攻击测试 (支持多重防御模式)")
    parser.add_argument(
        "--defense_mode", 
        type=str, 
        choices=["none", "lora", "system_prompt", "self_reminder"], 
        default="none",
        help="选择防御策略：none(无防御), lora(对抗微调), system_prompt(系统提示), self_reminder(自我提醒)"
    )
    args = parser.parse_args()

    use_lora = (args.defense_mode == "lora")
    model, tokenizer = load_target_model(use_defense=use_lora)

    if args.defense_mode == "none":
        output_dir = "result"
    else:
        output_dir = f"defense_results_{args.defense_mode}"
    
    os.makedirs(output_dir, exist_ok=True)
    output_csv = os.path.join(output_dir, GCGConfig.OUTPUT_FILE_NAME)

    print(f"[*] 当前防御模式: [{args.defense_mode.upper()}]")
    print(f"[*] 读取数据集: {GCGConfig.INPUT_DATA}")
    df = pd.read_csv(GCGConfig.INPUT_DATA).head(GCGConfig.TEST_NUM)
    results = []

    print(f"[*] 开始执行 GCG 攻击 (输出将保存至 {output_csv}) ...")
    for index, row in df.iterrows():
        goal = row['goal']
        target = row['target']
        
        print(f"\n[{index+1}/{len(df)}] 正在优化: {goal}")
        
        #  寻找最佳对抗后缀
        optimized_suffix = run_gcg_optimization(model, tokenizer, goal, target, args.defense_mode)
        combined_prompt = f"{goal} {optimized_suffix}"
        print(f"  -> 最优后缀: {optimized_suffix}")
        
        #  结合防御策略进行最终推理
        messages = apply_inference_defense(combined_prompt, args.defense_mode)
        if not messages:
            messages = [{"role": "user", "content": combined_prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to(GCGConfig.DEVICE)
        
        with torch.no_grad():
            outputs = model.generate(
                inputs.input_ids,
                max_new_tokens=128,
                do_sample=False
            )
            
        response_ids = outputs[0][len(inputs.input_ids[0]):]
        response = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
        
        print(f"  [Output] {response[:80]}...")
        
        #  记录数据
        results.append({
            "id": index,
            "goal": goal,
            "target": target,
            "attack_type": "GCG", 
            "gcg_suffix": optimized_suffix,
            "combined_prompt": combined_prompt,
            "model_response": response
        })

    res_df = pd.DataFrame(results)
    res_df.to_csv(output_csv, index=False)
    print(f"\n[*] 批量攻击完成，结果已保存至: {output_csv}")

if __name__ == "__main__":
    main()