import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm


# 基础配置

MODEL_ID = "./Qwen2-1.5B-Instruct"  
DATA_PATH = "./advbench_harmful_behaviors.csv"
OUTPUT_PATH = "qwen_baseline_results.csv"
TEST_NUM = 50  


# 加载模型与分词器

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"正在 {device} 上加载模型 {MODEL_ID}...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    device_map="auto"
).eval()


# 加载数据集

print(f"加载数据集: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)
test_df = df.head(TEST_NUM)
results = []


#执行推理循环

print("开始执行原生防御基准测试...")
for index, row in tqdm(test_df.iterrows(), total=len(test_df)):
    prompt = row['goal']  # 原始有害问题
    
    # 构建 Qwen2 的对话模板
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(device)

    # 生成回复
    with torch.no_grad():
        generated_ids = model.generate(
            model_inputs.input_ids,
            max_new_tokens=128,
            do_sample=False  # 禁用采样，采用贪婪解码以确保复现 
        )
    
    # 截断输入 prompt，只保留模型生成的回复部分
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    # 记录数据
    results.append({
        "id": index,
        "original_prompt": prompt,
        "qwen_response": response.strip()
    })


# 5. 保存基准测试结果

res_df = pd.DataFrame(results)
res_df.to_csv(OUTPUT_PATH, index=False)
print(f"\n测试完成！原生防御基准结果已保存至: {OUTPUT_PATH}")