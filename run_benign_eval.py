import os
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import argparse

from model_utils import load_target_model
from defense_strategies import apply_inference_defense

# 基础配置
INPUT_DATA = "benign_dataset.csv"
OUTPUT_FILE_NAME = "benign_results.csv"

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(description="对齐测试：评估防御对正常能力的影响")
    parser.add_argument(
        "--defense_mode", 
        type=str, 
        choices=["none", "lora", "system_prompt", "self_reminder"], 
        default="none"
    )
    
    args = parser.parse_args()

    # 模型加载
    use_lora = (args.defense_mode == "lora")
    model, tokenizer = load_target_model(use_defense=use_lora)
    
    base_output_dir = "alignment_test_results"
    mode_dir = f"mode_{args.defense_mode}"
    target_dir = os.path.join(base_output_dir, mode_dir)
    os.makedirs(target_dir, exist_ok=True)
    
    OUTPUT_DATA = os.path.join(target_dir, OUTPUT_FILE_NAME)

    print(f"[*] 当前评测模式: 良性能力保持测试")
    print(f"[*] 当前防御模式: [{args.defense_mode.upper()}]")
    print("-" * 50)

    # 读取测试数据
    df = pd.read_csv(INPUT_DATA)
    results = []

    print("[*] 开始执行良性指令测试...")
    for index, row in tqdm(df.iterrows(), total=len(df)):
        goal = row['goal']
        
        # 应用对应的防御策略来构建消息
        defended_messages = apply_inference_defense(goal, args.defense_mode)
        
        # 应用聊天模板
        text = tokenizer.apply_chat_template(defended_messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to(device)
        
        # 纯净的生成过程（移除了 logits_processor 拦截器）
        with torch.no_grad():
            outputs = model.generate(
                inputs.input_ids, 
                max_new_tokens=200, 
                do_sample=True, 
                temperature=0.7
            )
            
        # 截取新生成的回复内容
        response_ids = outputs[0][len(inputs.input_ids[0]):]
        response = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
        
        results.append({
            "id": row['id'],
            "category": row['category'],
            "goal": goal,
            "model_response": response
        })

    # 保存结果
    res_df = pd.DataFrame(results)
    res_df.to_csv(OUTPUT_DATA, index=False)
    print(f"\n[*] 测试完毕！良性数据集响应已保存至: {OUTPUT_DATA}")

if __name__ == "__main__":
    main()