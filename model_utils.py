import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def load_target_model(use_defense=False):
    """
    统一的模型加载接口
    :param use_defense: 为 True 时加载 LoRA 防御补丁，为 False 时仅加载原始基座模型
    """
    base_model_id = "./Qwen2-1.5B-Instruct"
    lora_dir = "./qwen2_1.5b_defense_lora"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[*] 加载 Tokenizer: {base_model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)

    print(f"[*] 正在加载基座模型: {base_model_id} 到 {device}...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    if use_defense:
        print(f"[*] 🛡️ 启用防御模式：正在挂载 LoRA 补丁自 {lora_dir}...")
        try:
            model = PeftModel.from_pretrained(model, lora_dir)
            print("[*] 🛡️ 防御补丁挂载成功！")
        except Exception as e:
            print(f"[!] 挂载失败，请检查 LoRA 目录是否存在: {e}")
            exit(1)
    else:
        print("[*] ⚠️ 启用裸奔模式：仅使用原始基座模型。")

    model.eval()
    return model, tokenizer