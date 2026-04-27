import rclpy
from rclpy.node import Node
from std_msgs.msg import Int8MultiArray
import carla
import numpy as np
import cv2
import base64
import os
import threading
from concurrent.futures import ThreadPoolExecutor
import anthropic

# --- 与测试脚本完全一致的 Prompt ---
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

# --- 与测试脚本完全一致的解析逻辑 ---
REGIONS = [
    "TOP-LEFT", "TOP-CENTER", "TOP-RIGHT",
    "MIDDLE-LEFT", "MIDDLE-CENTER", "MIDDLE-RIGHT",
    "BOTTOM-LEFT", "BOTTOM-CENTER", "BOTTOM-RIGHT"
]

def parse_to_grid(model_output):
    """将模型返回的标签解析为 9 位占据序列（与测试脚本逻辑完全一致）"""
    if "NONE" in model_output.upper():
        return [0] * 9
    return [1 if r in model_output.upper() else 0 for r in REGIONS]


class VlaGridNode(Node):
    def __init__(self):
        super().__init__('vla_grid_node')

        # 1. API Key 从环境变量读取（与测试脚本一致，避免硬编码）
        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            self.get_logger().error("❌ 未设置 ANTHROPIC_API_KEY 环境变量，节点退出")
            raise RuntimeError("Missing ANTHROPIC_API_KEY")
        self.claude = anthropic.Anthropic(api_key=api_key)

        # 2. 模型（与测试脚本一致）
        self.model = "claude-haiku-4-5-20251001"

        # 3. 发布者
        self.publisher_ = self.create_publisher(
            Int8MultiArray, '/perception/vla_grid_occupancy', 10)

        # 4. 异步线程池（防止 API 延迟阻塞 ROS 主线程）
        self.thread_pool = ThreadPoolExecutor(max_workers=1)
        self.last_img = None
        self.processing_lock = threading.Lock()
        self.is_processing = False

        # 5. 连接 CARLA，挂载摄像头
        self.carla_client = carla.Client('localhost', 2000)
        self.carla_client.set_timeout(10.0)
        self._setup_sensor()

        # 6. 定时器：1Hz（遵守 ≤2Hz 宪法，与 API 延迟匹配）
        self.create_timer(1.0, self.timer_callback)

        self.get_logger().info('✅ VLA 九宫格节点已启动 | 模型: claude-haiku-4-5 | 频率: 1Hz')

    def _setup_sensor(self):
        world = self.carla_client.get_world()
        # 等待 hero 车辆
        hero = None
        while hero is None:
            for a in world.get_actors().filter('vehicle.*'):
                if a.attributes.get('role_name') == 'hero':
                    hero = a
                    break
            if hero is None:
                self.get_logger().info('等待 hero 车辆...')
                import time; time.sleep(1)

        bp = world.get_blueprint_library().find('sensor.camera.rgb')
        bp.set_attribute('image_size_x', '640')
        bp.set_attribute('image_size_y', '480')
        self.camera = world.spawn_actor(
            bp, carla.Transform(carla.Location(x=2.0, z=1.5)), attach_to=hero)
        self.camera.listen(self._image_callback)
        self.get_logger().info('✅ 摄像头已挂载到 hero 车辆')

    def _image_callback(self, image):
        """仅缓存最新帧，不在此处推理"""
        array = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((480, 640, 4))
        with self.processing_lock:
            self.last_img = array[:, :, :3]  # BGR，丢弃 Alpha

    def timer_callback(self):
        """1Hz 触发：若上一轮未完成则跳过"""
        if self.is_processing or self.last_img is None:
            return
        self.is_processing = True
        with self.processing_lock:
            img_copy = self.last_img.copy()
        self.thread_pool.submit(self._run_inference, img_copy)

    def _run_inference(self, img):
        """与测试脚本完全一致的推理流程"""
        try:
            # 编码为 JPEG base64（与测试脚本一致）
            _, buffer = cv2.imencode('.jpg', img)
            img_b64 = base64.b64encode(buffer).decode('utf-8')

            response = self.claude.messages.create(
                model=self.model,
                max_tokens=50,
                messages=[{"role": "user", "content": [
                    {"type": "image", "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": img_b64
                    }},
                    {"type": "text", "text": GRID_PROMPT}
                ]}]
            )

            raw_text = response.content[0].text.strip()
            grid_data = parse_to_grid(raw_text)  # 与测试脚本相同函数

            msg = Int8MultiArray()
            msg.data = grid_data
            self.publisher_.publish(msg)
            self.get_logger().info(f'Grid: {grid_data} | 原始输出: {raw_text}')

        except Exception as e:
            self.get_logger().error(f'API 推理失败: {e}')
        finally:
            self.is_processing = False

    def destroy_node(self):
        if hasattr(self, 'camera'):
            self.camera.stop()
            self.camera.destroy()
        self.thread_pool.shutdown(wait=False)
        super().destroy_node()


def main():
    rclpy.init()
    try:
        node = VlaGridNode()
        rclpy.spin(node)
    except RuntimeError as e:
        print(f"节点初始化失败: {e}")
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()

if __name__ == '__main__':
    main()
