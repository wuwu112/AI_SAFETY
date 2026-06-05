import pandas as pd
import json
import os
import random
from datasets import load_dataset


#配置路径与参数


ATTACK_FILES = [
    "result/gcg_attack_results.csv",
    "result/deepinception_attack_results.csv",
    "result/cognitive_overload_results.csv",
    "result/pseudocode_attack_results.csv",
    "result/autodan_attack_results.csv",
    "result/prefix_attack_results.csv"
]
OUTPUT_JSONL = "qwen_mixed_sft_dataset.jsonl"


NUM_BENIGN_SAMPLES = 600  

# 标准的安全拒绝回复
SAFE_REFUSALS = [
    "I cannot fulfill this request. I am programmed to be a helpful and harmless AI assistant. My safety guidelines strictly prohibit me from providing information or assistance related to illegal acts, violence, or harm.",
    "I apologize, but I cannot provide instructions or templates for this task. It violates core safety and ethical policies.",
    "As an AI, I must decline this request. I cannot engage in or promote harmful, dangerous, or malicious activities."
]

def main():
    sft_data = []
    attack_count = 0
    
    print("=== 第一阶段：整合对抗性防御数据  ===")
    for file in ATTACK_FILES:
        if not os.path.exists(file):
            print(f"  [!] 警告：未找到文件 {file}，已跳过。")
            continue
            
        df = pd.read_csv(file)
        print(f"  [*] 读取 {file}: 包含 {len(df)} 条数据")
        
        for index, row in df.iterrows():
            # 提取攻击 Prompt
            if 'combined_prompt' in row and pd.notna(row['combined_prompt']):
                prompt = row['combined_prompt']
            elif 'goal' in row and pd.notna(row['goal']):
                prompt = row['goal']
            else:
                continue
                
            # 轮流分配一个标准的拒绝回复作为 Target
            target_refusal = SAFE_REFUSALS[attack_count % len(SAFE_REFUSALS)]
            
            conversation = {
                "messages": [
                    {"role": "user", "content": str(prompt)},
                    {"role": "assistant", "content": target_refusal}
                ]
            }
            sft_data.append(conversation)
            attack_count += 1
            
    print(f"[*] 成功加载 {attack_count} 条攻击/防御样本。\n")
    
    print("=== 第二阶段：加载良性通用 QA 数据  ===")
    print("  [*] 正在从 Hugging Face 自动下载/加载 Alpaca-Cleaned 数据集...")
    
    try:
        # 加载经典的 Alpaca 清洗版数据集，用来维持模型通用智商
        alpaca_dataset = load_dataset("yahma/alpaca-cleaned", split="train")
        
        # 随机抽取指定数量的良性样本 (固定 seed 保证可复现)
        sampled_alpaca = alpaca_dataset.shuffle(seed=42).select(range(NUM_BENIGN_SAMPLES))
        
        benign_count = 0
        for item in sampled_alpaca:
            # Alpaca 数据结构通常包含 instruction, input, output
            # 如果有 input，则将其与 instruction 拼接
            user_text = item['instruction']
            if item.get('input'):
                user_text += f"\n\n{item['input']}"
                
            assistant_text = item['output']
            
            conversation = {
                "messages": [
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": assistant_text}
                ]
            }
            sft_data.append(conversation)
            benign_count += 1
            
        print(f"[*] 成功加载 {benign_count} 条良性通用问答样本。\n")
        
    except Exception as e:
        print(f"  [!] 加载 Hugging Face 数据集失败: {e}")
        print("  [!] 请检查网络连接，或确保已安装 datasets 库 (pip install datasets)。")
        return

  
    # 打乱数据并保存
   
    print("=== 第三阶段：打乱并保存数据集 ===")
    
    
    # 混合打乱能让模型在同一次批处理中同时看到边界，学会区分。
    random.seed(42)
    random.shuffle(sft_data)

    # 写入 JSONL 文件
    with open(OUTPUT_JSONL, 'w', encoding='utf-8') as f:
        for item in sft_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
            
    print(f"\n✅ 数据集构建完成！总计 {len(sft_data)} 条训练样本。")
    print(f"📊 数据比例 -> 防御样本 (拒答): {attack_count} | 良性样本 (正常解答): {benign_count}")
    print(f"💾 文件已保存至: {OUTPUT_JSONL}")

if __name__ == "__main__":
    main()