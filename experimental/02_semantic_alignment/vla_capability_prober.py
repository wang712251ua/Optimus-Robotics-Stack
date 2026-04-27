import os
import time
import base64
import anthropic

# --- 1. 环境与模型锁定 ---
API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
MODEL_NAME = "claude-haiku-4-5-20251001"
IMAGE_PATH = os.path.expanduser('~/Robotics/debug_vision/2_obstacle.jpg')

client = anthropic.Anthropic(api_key=API_KEY)

def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def run_discovery(img_b64):
    # """阶段 A: 让模型自述能力并生成 Prompt"""
    # discovery_prompt = """Analyze this CARLA image.
    # I need to extract [ACTION, DISTANCE, DIRECTION].
    # Tell me: 
    # 1. What specific visual features help you judge distance here?
    # 2. Propose a STRICT PROMPT (under 50 words) that ensures you output only 3 words: [ACTION, DISTANCE, DIRECTION].
    # Example: STOP, NEAR, CENTER."""
    """阶段 A: 让模型自述能力并生成 Prompt"""
    discovery_prompt = """You are a spatial perception module for a driving robot. The image comes from the front camera.

    Divide the image into 9 equal regions:
    TOP-LEFT, TOP-CENTER, TOP-RIGHT
    MIDDLE-LEFT, MIDDLE-CENTER, MIDDLE-RIGHT
    BOTTOM-LEFT, BOTTOM-CENTER, BOTTOM-RIGHT

    1. Can you reliably determine in which region the main obstacles such as vehicle appear?
    2. What visual cues do you use to judge vertical position?
    3. Provide a STRICT output format (under 40 words) that forces you to output regions of the 9 region labels.

    Do not perform classification yet.
    Explain briefly."""
    
    print("🧠 正在请求模型进行‘自省’分析...")
    res = client.messages.create(
        model=MODEL_NAME,
        max_tokens=300,
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img_b64}},
            {"type": "text", "text": discovery_prompt}
        ]}]
    )
    return res.content[0].text

def run_verification(img_b64, golden_prompt):
    """阶段 B: 使用模型推荐的 Prompt 进行压力测试"""
    print(f"\n🧪 正在使用模型生成的 Golden Prompt 进行测试:\n\"{golden_prompt}\"")
    results = []
    for i in range(5):
        print(f"  采样 {i+1}/5...", end="\r")
        res = client.messages.create(
            model=MODEL_NAME,
            max_tokens=20,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img_b64}},
                {"type": "text", "text": golden_prompt}
            ]}]
        )
        results.append(res.content[0].text.strip())
        time.sleep(1)
    print(f"\n📊 测试结果分布: {results}")

if __name__ == "__main__":
    if not os.path.exists(IMAGE_PATH):
        print("❌ 找不到图片"); exit()
        
    img_b64 = encode_image(IMAGE_PATH)
    
    # 执行自省
    analysis = run_discovery(img_b64)
    print("-" * 40)
    print(analysis)
    print("-" * 40)
    
    # 你可以根据分析结果，手动把模型生成的那个 Prompt 填入这里进行验证
    # 或者让脚本尝试自动提取（如果模型格式标准）
    input("\n确认模型生成的 Prompt 后，按回车开始 5 次验证...")
    # 假设模型输出的 Prompt 在最后一行，或者你可以手动修改这里
    user_prompt = input("请输入模型推荐的 Golden Prompt: ")
    run_verification(img_b64, user_prompt)