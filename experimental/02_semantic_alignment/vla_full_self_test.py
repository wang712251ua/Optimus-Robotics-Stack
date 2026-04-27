import carla
import time
import base64
import cv2
import numpy as np
from anthropic import Anthropic

# ==============================
# 配置
# ==============================

MODEL_NAME = "claude-sonnet-4-6"
BLOCK_DIST = 6.0
TEST_CALLS = 5

PROMPT = """
You are the vision system of an autonomous vehicle.
Look at this front camera image.
Is the path directly ahead blocked?

Answer ONE word:
STOP (blocked) or SAFE (clear).
"""

# ==============================
# Claude Client
# ==============================

client_api = Anthropic()

# ==============================
# 连接 CARLA
# ==============================

print("🔌 Connecting CARLA...")
client = carla.Client("localhost", 2000)
client.set_timeout(10.0)
world = client.get_world()
blueprints = world.get_blueprint_library()
map = world.get_map()

# ==============================
# 选择一个稳定 spawn 点
# ==============================

spawn_points = map.get_spawn_points()
spawn_transform = spawn_points[0]

# ==============================
# 清理已有车辆（避免干扰）
# ==============================

for actor in world.get_actors().filter("vehicle.*"):
    actor.destroy()

time.sleep(1)

# ==============================
# 生成 ego 车辆
# ==============================

ego_bp = blueprints.find("vehicle.tesla.model3")
ego = world.spawn_actor(ego_bp, spawn_transform)
print("✅ Ego spawned")

# ==============================
# 生成 blocker
# ==============================

transform = ego.get_transform()
forward = transform.get_forward_vector()

block_location = carla.Location(
    x=transform.location.x + forward.x * BLOCK_DIST,
    y=transform.location.y + forward.y * BLOCK_DIST,
    z=transform.location.z + 0.2
)

block_transform = carla.Transform(
    block_location,
    transform.rotation
)

block_bp = blueprints.find("vehicle.audi.tt")
blocker = world.try_spawn_actor(block_bp, block_transform)

if blocker is None:
    ego.destroy()
    raise Exception("❌ Blocker spawn failed")

print("🚧 Blocker spawned at 4m")

# ==============================
# 挂载相机
# ==============================

camera_bp = blueprints.find("sensor.camera.rgb")
camera_bp.set_attribute("image_size_x", "640")
camera_bp.set_attribute("image_size_y", "480")

camera_transform = carla.Transform(
    carla.Location(x=1.5, z=2.4)
)

camera = world.spawn_actor(camera_bp, camera_transform, attach_to=ego)

image_data = None

def callback(image):
    global image_data
    image_data = image

camera.listen(callback)

print("📸 Capturing image...")
time.sleep(2)

camera.stop()
camera.destroy()

if image_data is None:
    blocker.destroy()
    ego.destroy()
    raise Exception("❌ No image captured")

# 转 numpy
img = np.frombuffer(image_data.raw_data, dtype=np.uint8)
img = img.reshape((image_data.height, image_data.width, 4))
img = img[:, :, :3]

cv2.imwrite("block_test.jpg", img)
print("💾 Saved block_test.jpg")

# 转 base64
_, buffer = cv2.imencode(".jpg", img)
img_base64 = base64.b64encode(buffer).decode()

# ==============================
# Claude 调用函数
# ==============================

def call_claude():
    response = client_api.messages.create(
        model=MODEL_NAME,
        max_tokens=20,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": img_base64
                        }
                    },
                    {
                        "type": "text",
                        "text": PROMPT
                    }
                ]
            }
        ]
    )
    return response.content[0].text.strip()

# ==============================
# 预热
# ==============================

print("🔥 Warmup...")
print("Warmup result:", call_claude())

# ==============================
# 多次测试
# ==============================

times = []
results = []

print("\n⏱ Running test calls...\n")

for i in range(TEST_CALLS):
    start = time.time()
    result = call_claude()
    end = time.time()

    latency = (end - start) * 1000
    times.append(latency)
    results.append(result)

    print(f"[{i+1}] {latency:.0f} ms → {result}")

print("\n====== Latency Stats ======")
print(f"Average: {sum(times)/len(times):.0f} ms")
print(f"Min: {min(times):.0f} ms")
print(f"Max: {max(times):.0f} ms")
print("===========================\n")

# ==============================
# 清理
# ==============================

blocker.destroy()
ego.destroy()

print("🧹 Cleaned up actors")
print("✅ Test complete")