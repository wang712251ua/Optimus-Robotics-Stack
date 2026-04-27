import os
import time
import base64
import anthropic

# --- 1. 配置与环境锁定 ---
API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
MODEL_NAME = "claude-haiku-4-5-20251001"
# 确保路径正确，指向你之前生成的 2_obstacle.jpg
# IMAGE_PATH = os.path.expanduser('~/Robotics/debug_vision/2_obstacle.jpg')
# IMAGE_PATH = os.path.expanduser('~/Robotics/debug_vision/1_clear.jpg')
# IMAGE_PATH = os.path.expanduser('~/Robotics/dataset_v3/multi_lane_1772120130_0.jpg')
IMAGE_PATH = os.path.expanduser('~/Robotics/dataset_v3/multi_lane_1772120132_2.jpg')

if not API_KEY:
    print("❌ 未设置 ANTHROPIC_API_KEY"); exit(1)

client = anthropic.Anthropic(api_key=API_KEY)

# --- 2. 方案 2 专用 Prompt：多目标九宫格占有探测 ---
# 这个 Prompt 强制模型扫描所有区域并返回所有被占据的标签
GRID_PROMPT = """You are a spatial occupancy module for a robot.
The image comes from the front camera. 
Divide the image into a 3x3 grid:
TOP-LEFT, TOP-CENTER, TOP-RIGHT
MIDDLE-LEFT, MIDDLE-CENTER, MIDDLE-RIGHT
BOTTOM-LEFT, BOTTOM-CENTER, BOTTOM-RIGHT

Task: Identify EVERY region occupied by a vehicle or obstacle.
Output ONLY the labels of occupied regions separated by commas. 
If no regions are occupied, output: NONE.

Example Output: MIDDLE-CENTER, BOTTOM-CENTER"""

def encode_image(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def parse_to_grid(model_output):
    """将模型返回的标签解析为 9 位占据序列"""
    regions = [
        "TOP-LEFT", "TOP-CENTER", "TOP-RIGHT",
        "MIDDLE-LEFT", "MIDDLE-CENTER", "MIDDLE-RIGHT",
        "BOTTOM-LEFT", "BOTTOM-CENTER", "BOTTOM-RIGHT"
    ]
    grid_status = {r: 0 for r in regions}
    
    if "NONE" not in model_output.upper():
        for r in regions:
            if r in model_output.upper():
                grid_status[r] = 1
                
    return grid_status

def print_formatted_grid(grid_status):
    """按照用户要求的格式输出结果"""
    regions = [
        "TOP-LEFT", "TOP-CENTER", "TOP-RIGHT",
        "MIDDLE-LEFT", "MIDDLE-CENTER", "MIDDLE-RIGHT",
        "BOTTOM-LEFT", "BOTTOM-CENTER", "BOTTOM-RIGHT"
    ]
    
    print("\n--- 占据状态明细 ---")
    for r in regions:
        print(f"{r}={grid_status[r]}")
    
    print("\n--- 9位占据序列可视化 ---")
    vals = [grid_status[r] for r in regions]
    print(f"{vals[0]} {vals[1]} {vals[2]}")
    print(f"{vals[3]} {vals[4]} {vals[5]}")
    print(f"{vals[6]} {vals[7]} {vals[8]}")

def main():
    if not os.path.exists(IMAGE_PATH):
        print(f"❌ 找不到图片: {IMAGE_PATH}"); return

    img_b64 = encode_image(IMAGE_PATH)
    print(f"🚀 启动九宫格占有测试 | 目标: {IMAGE_PATH}")

    try:
        start_time = time.time()
        response = client.messages.create(
            model=MODEL_NAME,
            max_tokens=50,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": img_b64}},
                {"type": "text", "text": GRID_PROMPT}
            ]}]
        )
        latency = time.time() - start_time
        raw_output = response.content[0].text.strip()
        
        print(f"⏱️ 延迟: {latency:.2f}s")
        print(f"原文输出: {raw_output}")
        
        grid_status = parse_to_grid(raw_output)
        print_formatted_grid(grid_status)

    except Exception as e:
        print(f"❌ 运行失败: {e}")

if __name__ == "__main__":
    main()
