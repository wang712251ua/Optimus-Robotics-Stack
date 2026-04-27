import os
import torch
from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor, BitsAndBytesConfig
from PIL import Image
import time

# 1. 显存红线配置 (4-bit NF4)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4"
)

# model_id = "google/paligemma-3b-pt-224"
model_id = "google/paligemma-3b-mix-224"
coco_path = os.path.expanduser('~/Robotics/data/coco/images/val2017')
sample_image = os.path.join(coco_path, os.listdir(coco_path)[0])

print(f"📦 正在载入 4-bit 模型 (稳态显存目标 < 4GB)...")

processor = PaliGemmaProcessor.from_pretrained(model_id)
model = PaliGemmaForConditionalGeneration.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto"
)

# 2. 构造 Prompt (符合 PaliGemma-2 官方规范)
prompt = "<image>What obstacle action is needed? Answer with one of: AVOID_LEFT, AVOID_RIGHT, SLOW_DOWN, STOP, CLEAR\n"
# prompt = "<image>detect obstacles and categorize: AVOID_LEFT, AVOID_RIGHT, SLOW_DOWN, STOP, or CLEAR\n"
# prompt = "detect obstacles and categorize: AVOID_LEFT, AVOID_RIGHT, SLOW_DOWN, STOP, or CLEAR"

def verify_vla():
    raw_image = Image.open(sample_image).convert("RGB")
    # 手动处理输入以获取 input_ids 长度，方便切片
    inputs = processor(text=prompt, images=raw_image, return_tensors="pt").to("cuda")
    input_len = inputs["input_ids"].shape[-1] # 获取输入 token 长度 [cite: 2]

    start_time = time.time()
    # Greedy 搜索保证控制唯一性 [cite: 3]
    # output = model.generate(**inputs, max_new_tokens=10, do_sample=False)
    
    # --- 核心改进：只解码新生成的 token，避免提取失败 ---
    # new_tokens = output[0][input_len:] 
    # intent = processor.decode(new_tokens, skip_special_tokens=True).strip()

    output = model.generate(**inputs, max_new_tokens=50, do_sample=False)

    # 先打印完整原始输出，不做任何裁剪
    full = processor.decode(output[0], skip_special_tokens=True)
    print(f"完整输出: {full}")

    # 再打印切片部分
    new_tokens = output[0][input_len:]
    intent = processor.decode(new_tokens, skip_special_tokens=True).strip()
    print(f"切片输出: {intent}")

    print("\n" + "="*30)
    print(f"🎯 提取意图: {intent}")
    print(f"⏱️ 推理延迟: {(time.time() - start_time)*1000:.2f} ms")
    # 此时在另一个终端查看 watch -n 1 nvidia-smi
    print(f"💾 稳态显存占用: {torch.cuda.memory_reserved()/1e9:.2f} GB")
    print(f"💾 Reserved: {torch.cuda.memory_reserved()/1e9:.2f} GB")
    print(f"💾 Allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")
    print("="*30)

if __name__ == "__main__":
    verify_vla()