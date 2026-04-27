"""
vla_describe.py - 让模型描述图片，诊断模型对 CARLA 场景的理解能力
第一步：看模型怎么描述图片
第二步：根据描述设计诱导 prompt
用法：
  终端1: python3 run_scene.py
  终端2: python3 run_scene_stress.py
  终端3: python3 vla_describe.py
"""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import time
import threading
import torch
import carla
import numpy as np
from PIL import Image as PILImage
from transformers import (
    PaliGemmaForConditionalGeneration,
    PaliGemmaProcessor,
    BitsAndBytesConfig
)
from ultralytics import YOLO

# ── 配置 ─────────────────────────────────────────────────────
CARLA_HOST  = 'localhost'
CARLA_PORT  = 2000
SAVE_DIR    = os.path.expanduser("~/Robotics/vla_describe/")
VLA_FREQ    = 15      # 每15帧描述一次，给模型足够时间
MAX_SAVE    = 50      # 最多保存50张（每张都有价值）
RUN_MINUTES = 6

os.makedirs(SAVE_DIR, exist_ok=True)

# ── 两个描述 Prompt ───────────────────────────────────────────

# 第一个：让模型自由描述，不加任何限制
PROMPT_DESCRIBE = (
    "<image>You are a camera mounted on the front of a vehicle. "
    "Describe in detail what you see ahead."
)

# 第二个：让模型描述后给出判断
PROMPT_DESCRIBE_THEN_JUDGE = (
    "<image>You are a camera mounted on the front of a vehicle. "
    "First describe what you see, then say if it is safe to continue."
)

# ── 加载模型 ─────────────────────────────────────────────────
print("📦 加载 YOLO...")
yolo = YOLO('yolov8n.pt')

print("📦 加载 VLA (4-bit)...")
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
torch.cuda.empty_cache()
print(f"✅ 模型加载完成 | Allocated: {torch.cuda.memory_allocated()/1e9:.2f}GB\n")

# ── 状态 ─────────────────────────────────────────────────────
frame_count = 0
vla_count   = 0
lock        = threading.Lock()

@torch.inference_mode()
def infer(pil_img, prompt, max_tokens=60):
    """生成描述性文本，token 数更多"""
    inputs = processor(
        text=prompt, images=pil_img, return_tensors="pt"
    ).to("cuda")
    input_len = inputs["input_ids"].shape[-1]
    output = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        do_sample=False
    )
    return processor.decode(
        output[0][input_len:], skip_special_tokens=True
    ).strip()

# ── CARLA 图像回调 ────────────────────────────────────────────
def image_callback(image):
    global frame_count, vla_count

    if not lock.acquire(blocking=False):
        return
    try:
        frame_count += 1
        if frame_count % VLA_FREQ != 0:
            return

        vla_count += 1

        # BGRA → RGB
        array   = np.frombuffer(image.raw_data, dtype=np.uint8)
        array   = array.reshape((image.height, image.width, 4))
        cv_img  = array[:, :, :3][:, :, ::-1].copy()
        pil_img = PILImage.fromarray(cv_img)

        # YOLO（判断是否有大物体，决定是否值得保存）
        detections = []
        results = yolo.predict(source=cv_img, device=0, verbose=False, max_det=5)
        if results and len(results[0].boxes) > 0:
            for box in results[0].boxes:
                xywh   = box.xywh[0].cpu().numpy()
                rel_x  = float((320 - xywh[0]) / 100)
                bbox_w = float(xywh[2])
                detections.append((rel_x, bbox_w))

        has_big_obj = detections and max(d[1] for d in detections) > 150
        yolo_info   = (
            f"{len(detections)}obj w={max(d[1] for d in detections):.0f}px"
            if detections else "no object"
        )

        # VLA 描述（两种 prompt）
        desc1 = infer(pil_img, PROMPT_DESCRIBE, max_tokens=60)
        desc2 = infer(pil_img, PROMPT_DESCRIBE_THEN_JUDGE, max_tokens=80)

        # 打印
        print(f"\n{'='*60}")
        print(f"[{vla_count:04d}] YOLO: {yolo_info}")
        print(f"  📝 描述: {desc1}")
        print(f"  🤔 描述+判断: {desc2}")

        # 保存条件：有大物体或描述里包含关键词
        danger_words = [
            "car", "vehicle", "truck", "bus", "block",
            "obstacle", "close", "near", "stop", "danger"
        ]
        desc_has_danger = any(
            w in desc1.lower() or w in desc2.lower()
            for w in danger_words
        )

        if has_big_obj or desc_has_danger:
            files = sorted(os.listdir(SAVE_DIR))
            if len(files) < MAX_SAVE:
                # 文件名包含描述关键词，方便查看
                short_desc = desc1[:30].replace(' ', '_').replace('/', '')
                fname = f"{vla_count:04d}_{'BIG' if has_big_obj else 'txt'}_{short_desc}.jpg"
                pil_img.save(os.path.join(SAVE_DIR, fname), quality=85)
                print(f"  💾 已保存: {fname}")

    finally:
        lock.release()

# ── 连接 CARLA ────────────────────────────────────────────────
print("🔌 连接 CARLA...")
client = carla.Client(CARLA_HOST, CARLA_PORT)
client.set_timeout(10.0)
world  = client.get_world()

print("⏳ 等待 hero 车辆...")
hero = None
while hero is None:
    for actor in world.get_actors().filter('vehicle.*'):
        if actor.attributes.get('role_name') == 'hero':
            hero = actor
            break
    if hero is None:
        time.sleep(1)
print(f"✅ 找到 hero: {hero.type_id}")

bp = world.get_blueprint_library().find('sensor.camera.rgb')
bp.set_attribute('image_size_x', '640')
bp.set_attribute('image_size_y', '480')
bp.set_attribute('sensor_tick', '0.1')
camera = world.spawn_actor(
    bp,
    carla.Transform(carla.Location(x=2.0, z=1.5)),
    attach_to=hero
)
camera.listen(image_callback)
print("✅ 相机已挂载，开始描述...\n")
print("重点观察：")
print("  1. 有大障碍物时（YOLO w>150），模型描述了什么？")
print("  2. 模型描述里有没有出现 car/vehicle/block 等词？")
print("  3. 描述+判断 prompt 里模型最后说 safe 还是 dangerous？\n")

# ── 主循环 ────────────────────────────────────────────────────
start_time = time.time()
try:
    while True:
        time.sleep(1)
        if (time.time() - start_time) / 60 >= RUN_MINUTES:
            print(f"\n⏰ 已运行 {RUN_MINUTES} 分钟，结束采集")
            break
except KeyboardInterrupt:
    print("\n⚠️ 用户中断")
finally:
    camera.stop()
    camera.destroy()

print(f"\n✅ 完成 | 共描述 {vla_count} 帧")
print(f"📁 截图保存至: {SAVE_DIR}")
print()
print("下一步分析：")
print("  ✅ 描述里出现 car/truck/block → 模型能识别障碍，设计诱导 prompt")
print("  ❌ 描述里没有 car/vehicle    → 模型看不懂 CARLA 场景，需换模型")
