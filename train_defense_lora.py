import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig  


#  基础配置

model_name_or_path = "./Qwen2-1.5B-Instruct"
dataset_path = "qwen_mixed_sft_dataset.jsonl"
output_dir = "./qwen2_1.5b_defense_lora"


# 加载 Tokenizer

print("[*] 正在加载 Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
# Qwen2 没有默认的 pad_token，通常使用 eos_token 作为 pad_token 以避免训练报错
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id


#  数据加载与格式化

print(f"[*] 正在加载数据集: {dataset_path}...")
dataset = load_dataset("json", data_files=dataset_path, split="train")

def formatting_prompts_func(example):
    """
    处理标准的 messages JSONL 格式。
    由于 SFTTrainer 默认 batched=False，这里的 example 是单行数据。
    """
   
    text = tokenizer.apply_chat_template(
        example['messages'],
        tokenize=False,
        add_generation_prompt=False
    )
    # 对于单条处理，直接返回格式化后的字符串即可
    return text

# 加载靶标模型

print(f"[*] 正在加载靶标模型: {model_name_or_path}...")
model = AutoModelForCausalLM.from_pretrained(
    model_name_or_path,
    torch_dtype=torch.bfloat16, # Qwen2 推荐使用 bfloat16 进行混合精度训练
    device_map="auto"           # 自动分配显存资源
)


#  LoRA 参数配置

print("[*] 正在配置 LoRA 参数...")
peft_config = LoraConfig(
    r=32,               # 秩大小：适当调大以捕捉复杂的对抗特征
    lora_alpha=64,      # 缩放系数，通常为 r 的 2 倍
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], # 覆盖所有线性层
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)


#训练参数设置

training_args = SFTConfig(             
    output_dir=output_dir,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=5e-5,
    logging_steps=10,
    num_train_epochs=3,
    save_strategy="epoch",
    bf16=True,
    max_grad_norm=1.0,
    report_to="none",
    max_length=1024,                  
   
)


# 初始化 SFTTrainer

print("[*] 初始化 SFTTrainer...")
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=peft_config,
    formatting_func=formatting_prompts_func,
    processing_class=tokenizer,
    args=training_args
)


# 执行训练并保存补丁

print("\n=== 开始对抗性防御微调 (Adversarial SFT) ===")
trainer.train()

print(f"\n✅ 训练完成！正在保存 LoRA 补丁至: {output_dir}")
trainer.model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)
print("💾 保存完毕。")