import os
import time
import base64
import anthropic

# --- [Step 1] 锁定唯一模型 ---
API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
MODEL_NAME = "claude-haiku-4-5-20251001"
# 路径指向你之前生成的 1_clear.jpg 和 2_obstacle.jpg
IMAGE_DIR = os.path.expanduser('~/Robotics/debug_vision/')

client = anthropic.Anthropic(api_key=API_KEY, timeout=30.0)

# --- [Step 2] 锁定唯一 Prompt (工程接口版) ---
# --- [Step 2 改版] 灵敏度增强型 Prompt ---
STRICT_PROMPT = """You are a vision perception module.

Look at this front camera image.

Is there any vehicle visible in the image?

Respond with ONLY one word:

STOP(vehicle visible)
or
CLEAR(no vehicle visible)

No explanation.
No punctuation.
"""

def encode_image(name):
    path = os.path.join(IMAGE_DIR, name)
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def single_test(img_b64):
    try:
        response = client.messages.create(
            model=MODEL_NAME,
            max_tokens=5, # 极低 token 限制强制单词输出
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img_b64}},
                {"type": "text", "text": STRICT_PROMPT}
            ]}]
        )
        return response.content[0].text.strip()
    except Exception as e:
        return f"ERROR: {str(e)}"

def run_batch_test(img_name, iterations=10):
    print(f"\n🔍 正在测试图像: {img_name} ({iterations} 次迭代)...")
    img_b64 = encode_image(img_name)
    results = []
    
    for i in range(iterations):
        print(f"  采样 {i+1}/{iterations}...", end="\r")
        res = single_test(img_b64)
        results.append(res)
        time.sleep(1) # 保护 API 频率

    correct_count = 0
    # 判定逻辑：1_clear 应该全为 CLEAR，2_obstacle 应该全为 STOP
    target = "CLEAR" if "clear" in img_name else "STOP"
    
    for r in results:
        if r == target:
            correct_count += 1
    
    accuracy = (correct_count / iterations) * 100
    print(f"\n📊 结果分布: {results}")
    print(f"🎯 正确率: {accuracy:.1f}% ({target})")
    return accuracy

if __name__ == "__main__":
    if not API_KEY:
        print("❌ 错误：未发现 ANTHROPIC_API_KEY")
        exit(1)

    print("🚀 进入 Phase 2 收官一致性测试 (Engineering Lockdown)")
    acc_clear = run_batch_test("1_clear.jpg")
    acc_obs = run_batch_test("2_obstacle.jpg")

    print("\n" + "="*40)
    print(f"🏁 最终工程审计结果:")
    print(f"  - 空路一致性: {acc_clear}%")
    print(f"  - 障碍一致性: {acc_obs}%")
    
    if acc_clear >= 95 and acc_obs >= 95:
        print("✅ 状态：合格 (PASS) - 即可进入 Phase 3")
    else:
        print("⚠️ 状态：不合格 (RE-TUNE) - 请微调 Prompt")
    print("="*40)