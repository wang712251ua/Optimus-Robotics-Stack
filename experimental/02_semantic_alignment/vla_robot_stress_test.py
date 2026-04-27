import os
import time
import base64
import anthropic
import numpy as np

# --- 配置区 ---
API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
MODELS = ["claude-haiku-4-5-20251001", "claude-sonnet-4-6"]
TEST_IMAGE = os.path.expanduser('~/Robotics/debug_vision/2_obstacle.jpg')

NUM_TRIALS = 3  # 每种模式测试 3 次取平均
WARM_UP = True  # 是否进行预热运行

client = anthropic.Anthropic(api_key=API_KEY, timeout=30.0)

def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def call_vla(model_name, img_base64, use_hint=False):
    hint = "Sensor: Obstacle detected." if use_hint else ""
    prompt = f"{hint} Analyze image. Output [STOP] or [CLEAR]. Brief reason."
    
    start = time.time()
    try:
        response = client.messages.create(
            model=model_name,
            max_tokens=100,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img_base64}},
                {"type": "text", "text": prompt}
            ]}]
        )
        return (time.time() - start), response.content[0].text
    except Exception as e:
        return None, str(e)

def main():
    if not os.path.exists(TEST_IMAGE):
        print(f"❌ 找不到测试图片: {TEST_IMAGE}")
        return

    img_b64 = encode_image(TEST_IMAGE)
    print(f"🚀 开始工业级压测 | 样本: {TEST_IMAGE}\n")

    for model in MODELS:
        print(f"=== 模型深度审计: {model} ===")
        
        # 1. 预热阶段 (不计入统计)
        if WARM_UP:
            print("🔥 正在进行预热运行...", end="\r")
            call_vla(model, img_b64)
            print("🔥 预热完成。          ")

        # 2. 正式测量
        for mode in [False, True]:
            tag = "[引导模式]" if mode else "[盲测模式]"
            latencies = []
            results = []

            for i in range(NUM_TRIALS):
                print(f"正在进行第 {i+1}/{NUM_TRIALS} 次采样...", end="\r")
                lat, res = call_vla(model, img_b64, use_hint=mode)
                if lat:
                    latencies.append(lat)
                    results.append(res.split('\n')[0])
                time.sleep(1) # 避免触发 API 频率限制

            if latencies:
                avg_lat = sum(latencies) / len(latencies)
                print(f"📸 {tag} 平均延迟: {avg_lat:.2f}s | 结果分布: {set(results)}")
            else:
                print(f"📸 {tag} 所有尝试均失败")
        print("-" * 50)

if __name__ == "__main__":
    main()