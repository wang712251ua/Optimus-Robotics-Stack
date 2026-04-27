"""
vla_debug_carla.py - VLA 快速调试脚本（无 ROS）
功能：
  1. 直接连接 CARLA 获取相机图像
  2. 运行 YOLO 几何检测（支持多物体）
  3. 同时测试三种 Prompt 方案
  4. 打印对比结果 + 保存有意义截图
用法：
  终端1: python3 run_scene_stress.py
  终端2: python3 vla_debug_carla.py
"""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import time
import threading
import torch
import carla
import numpy as np
from PIL import Image as PILImage
from collections import Counter
from ultralytics import YOLO
from transformers import (
    PaliGemmaForConditionalGeneration,
    PaliGemmaProcessor,
    BitsAndBytesConfig
)

# ── 配置 ─────────────────────────────────────────────────────
CARLA_HOST  = 'localhost'
CARLA_PORT  = 2000
SAVE_DIR    = os.path.expanduser("~/Robotics/vla_debug/")
VLA_FREQ    = 10      # 每几帧运行一次 VLA（10帧 = 约1Hz）
MAX_SAVE    = 100     # 最多保存截图数量
RUN_MINUTES = 5       # 运行几分钟后自动打印报告并退出

os.makedirs(SAVE_DIR, exist_ok=True)

# ── Prompt 方案 ───────────────────────────────────────────────

# 方案A：纯视觉（Claude 设计，修复版）
# 修复：明确说明判断标准是"车辆或障碍物"而不是路面文字
PROMPT_A = (
    "<image>You are looking through a front camera of a moving vehicle. "
    "Ignore road markings and signs. "
    "Is there a VEHICLE or OBSTACLE blocking the path? "
    "Answer one word: "
    "STOP (vehicle blocking), SLOW (vehicle ahead), "
    "LEFT (avoid left), RIGHT (avoid right), SAFE (no vehicle blocking)."
)

# 方案B：严格单词约束（ChatGPT 精化）
PROMPT_B = (
    "<image>Front camera of a moving vehicle. "
    "One word answer only - "
    "STOP=road blocked, "
    "SLOW=obstacle ahead, "
    "LEFT=obstacle right side steer left, "
    "RIGHT=obstacle left side steer right, "
    "SAFE=clear. "
    "Answer:"
)

# 方案C：YOLO 多物体坐标注入（Gemini 方向）
def make_prompt_c(detections):
    """
    detections: list of (rel_x, bbox_w)
      rel_x  = (320 - center_x) / 100, 正值=偏左, 负值=偏右
      bbox_w = 边界框宽度(像素), 越大表示物体越近
    """
    if not detections:
        info = "Sensor: no object detected."

    elif len(detections) == 1:
        rel_x, bbox_w = detections[0]
        side = "left of center" if rel_x > 0 else "right of center"
        size = "large" if bbox_w > 100 else "medium" if bbox_w > 50 else "small"
        info = f"Sensor: {size} object {side} (width={bbox_w:.0f} pixels)."

    else:
        # 多物体：找宽度最大的（最近/最紧迫）并报告总数
        primary_rel_x, primary_w = max(detections, key=lambda x: x[1])
        side = "left of center" if primary_rel_x > 0 else "right of center"
        size = "large" if primary_w > 100 else "medium" if primary_w > 50 else "small"
        info = (
            f"Sensor: {len(detections)} objects detected. "
            f"Closest is {size}, {side} (width={primary_w:.0f} pixels)."
        )

    return (
        f"<image>{info} "
        "One word only: STOP, SLOW, LEFT, RIGHT, or SAFE?"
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

# ── 统计容器 ─────────────────────────────────────────────────
stats       = {"A": Counter(), "B": Counter(), "C": Counter()}
frame_count = 0
vla_count   = 0
lock        = threading.Lock()

# ── VLA 推理 ─────────────────────────────────────────────────
VALID_LABELS = {"STOP", "SLOW", "LEFT", "RIGHT", "SAFE"}

@torch.inference_mode()
def infer(pil_img, prompt):
    inputs = processor(
        text=prompt, images=pil_img, return_tensors="pt"
    ).to("cuda")
    input_len = inputs["input_ids"].shape[-1]
    output = model.generate(**inputs, max_new_tokens=5, do_sample=False)
    raw  = processor.decode(
        output[0][input_len:], skip_special_tokens=True
    ).strip()
    word = raw.split()[0].upper() if raw.split() else "SAFE"
    # 非预期输出归为 SAFE，避免污染统计
    return word if word in VALID_LABELS else "SAFE"

# ── CARLA 图像回调 ────────────────────────────────────────────
def image_callback(image):
    global frame_count, vla_count

    if not lock.acquire(blocking=False):
        return  # 上帧还没处理完，跳过本帧
    try:
        frame_count += 1

        # BGRA → RGB
        array  = np.frombuffer(image.raw_data, dtype=np.uint8)
        array  = array.reshape((image.height, image.width, 4))
        cv_img = array[:, :, :3][:, :, ::-1].copy()
        pil_img = PILImage.fromarray(cv_img)

        # A. YOLO 推理（每帧，支持多物体）
        detections = []
        results = yolo.predict(source=cv_img, device=0, verbose=False, max_det=5)
        if results and len(results[0].boxes) > 0:
            for box in results[0].boxes:
                xywh  = box.xywh[0].cpu().numpy()
                rel_x = float((320 - xywh[0]) / 100)
                bbox_w = float(xywh[2])
                detections.append((rel_x, bbox_w))

        # YOLO 摘要文字（用于日志）
        if detections:
            primary_rel_x, primary_w = max(detections, key=lambda x: x[1])
            yolo_info = (
                f"{len(detections)}obj "
                f"rel_x={primary_rel_x:+.2f} "
                f"w={primary_w:.0f}px"
            )
        else:
            yolo_info = "no object         "

        # B. VLA 推理（降频）
        if frame_count % VLA_FREQ != 0:
            return

        vla_count += 1
        prompt_c = make_prompt_c(detections)

        result_a = infer(pil_img, PROMPT_A)
        result_b = infer(pil_img, PROMPT_B)
        result_c = infer(pil_img, prompt_c)

        stats["A"][result_a] += 1
        stats["B"][result_b] += 1
        stats["C"][result_c] += 1

        alloc = torch.cuda.memory_allocated() / 1e9
        print(
            f"[{vla_count:04d}] YOLO:{yolo_info:<24}"
            f"| A:{result_a:<6} B:{result_b:<6} C:{result_c:<6}"
            f"| {alloc:.2f}GB"
        )

        # 只保存三种结果不全是 SAFE 的帧
        interesting = not all(r == "SAFE" for r in [result_a, result_b, result_c])
        if interesting:
            files = sorted(os.listdir(SAVE_DIR))
            if len(files) < MAX_SAVE:
                fname = (
                    f"{vla_count:04d}"
                    f"_A{result_a}"
                    f"_B{result_b}"
                    f"_C{result_c}.jpg"
                )
                pil_img.save(os.path.join(SAVE_DIR, fname), quality=80)

    finally:
        lock.release()

# ── 连接 CARLA ────────────────────────────────────────────────
print("🔌 连接 CARLA...")
client = carla.Client(CARLA_HOST, CARLA_PORT)
client.set_timeout(10.0)
world = client.get_world()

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

# 挂载相机
bp = world.get_blueprint_library().find('sensor.camera.rgb')
bp.set_attribute('image_size_x', '640')
bp.set_attribute('image_size_y', '480')
bp.set_attribute('sensor_tick', '0.1')  # 10Hz
camera = world.spawn_actor(
    bp,
    carla.Transform(carla.Location(x=2.0, z=1.5)),
    attach_to=hero
)
camera.listen(image_callback)

print("✅ 相机已挂载，开始采集...\n")
print(f"{'编号':^6} {'YOLO':^28} {'A':^8} {'B':^8} {'C':^8} {'显存':^8}")
print("-" * 75)

# ── 主循环 ────────────────────────────────────────────────────
start_time = time.time()
try:
    while True:
        time.sleep(1)
        if (time.time() - start_time) / 60 >= RUN_MINUTES:
            print(f"\n⏰ 已运行 {RUN_MINUTES} 分钟，自动生成报告...")
            break
except KeyboardInterrupt:
    print("\n⚠️ 用户中断，生成报告...")
finally:
    camera.stop()
    camera.destroy()

# ── 最终报告 ──────────────────────────────────────────────────
print("\n" + "="*65)
print(f"📊 最终统计报告（共 {vla_count} 次 VLA 推理）\n")

prompt_names = {
    "A": "A_pure_vision    (Claude)",
    "B": "B_strict_single  (ChatGPT)",
    "C": "C_yolo_inject    (Gemini)",
}

best_name      = None
best_diversity = 0

for key, name in prompt_names.items():
    dist      = stats[key]
    total     = sum(dist.values()) or 1
    diversity = len(dist)
    safe_pct  = (dist.get("SAFE", 0) / total) * 100

    print(f"  [{name}]")
    for label, cnt in dist.most_common():
        bar = "█" * int(cnt / total * 20)
        print(f"    {label:<6} {cnt:>4}次 ({cnt/total*100:4.0f}%) {bar}")
    print(f"    → 多样性:{diversity}种 | SAFE占比:{safe_pct:.0f}%\n")

    if diversity > best_diversity:
        best_diversity = diversity
        best_name      = name

print("="*65)
print(f"🏆 最佳 Prompt: {best_name}（{best_diversity} 种不同输出）")
print(f"📁 有意义截图已保存至: {SAVE_DIR}")
print()
print("下一步建议：")
print("  ✅ 多样性 ≥ 2 → 把最佳 Prompt 告诉 Claude，生成 ROS 版 perception_hub")
print("  ❌ 全 SAFE    → 把 run_scene_stress.py 的 SPAWN_DISTANCE 改为 2 米再测")
print("="*65)
