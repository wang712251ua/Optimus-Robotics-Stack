"""
VLA 模型能力测试脚本
目标：验证模型是否能对不同场景输出不同风险标签
用法：python3 test_vla_capability.py
"""
import os
import torch
from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor, BitsAndBytesConfig
from PIL import Image

# ── 配置 ──────────────────────────────────────────
COCO_PATH = os.path.expanduser("~/Robotics/data/coco/images/val2017")
# 手动指定几张图片文件名，选有车的和没车的各几张
# 先用前20张，看输出分布
TEST_COUNT = 20

# ChatGPT 建议的语义标签 prompt
PROMPT = """<image>
You are a robotic obstacle-risk classifier.
Classify the scene into ONE of the following:
SAFE_PATH - No obstacle affecting forward motion.
PARTIAL_BLOCK - Obstacle present but path around it exists.
FULL_BLOCK - Obstacle directly blocking forward path.
MULTI_OBJECT - Multiple obstacles increasing complexity.
Respond with ONLY one category word.
"""

# ── 加载模型 ──────────────────────────────────────
print("📦 加载模型...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4"
)
processor = PaliGemmaProcessor.from_pretrained("google/paligemma-3b-mix-224")
model = PaliGemmaForConditionalGeneration.from_pretrained(
    "google/paligemma-3b-mix-224",
    quantization_config=bnb_config,
    device_map="auto"
)
print("✅ 模型加载完成\n")

# ── 测试 ──────────────────────────────────────────
files = sorted(os.listdir(COCO_PATH))[:TEST_COUNT]
results = []

for fname in files:
    fpath = os.path.join(COCO_PATH, fname)
    img = Image.open(fpath).convert("RGB")
    
    inputs = processor(
        text=PROMPT, images=img, return_tensors="pt"
    ).to("cuda")
    input_len = inputs["input_ids"].shape[-1]
    
    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=5, do_sample=False
        )
    
    result = processor.decode(
        output[0][input_len:], skip_special_tokens=True
    ).strip()
    
    results.append((fname, result))
    print(f"{fname}: {result}")

# ── 统计分布 ──────────────────────────────────────
print("\n" + "="*40)
print("📊 输出分布统计：")
from collections import Counter
dist = Counter(r for _, r in results)
for label, count in dist.most_common():
    pct = count / len(results) * 100
    print(f"  {label:<20} {count:>3} 次  ({pct:.0f}%)")

print("\n🎯 判断标准：")
print("  ✅ 出现 ≥2 种标签 → 模型有区分能力，继续 CARLA 测试")
print("  ❌ 全部同一标签  → 模型对此 prompt 不敏感，需换模型或调整")
print("="*40)
