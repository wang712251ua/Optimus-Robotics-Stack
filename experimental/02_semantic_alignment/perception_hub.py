import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Float32MultiArray
import torch
import carla
import numpy as np
from ultralytics import YOLO
from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor, BitsAndBytesConfig
from PIL import Image as PILImage
import threading

class PerceptionHubNode(Node):
    def __init__(self):
        super().__init__('perception_hub_node')

        # --- 1. 初始化 YOLOv8n ---
        self.yolo = YOLO('yolov8n.pt')

        # --- 2. 初始化 VLA (4-bit Mix) ---
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4"
        )
        self.vla_id = "google/paligemma-3b-mix-224"
        self.vla_processor = PaliGemmaProcessor.from_pretrained(self.vla_id)
        self.vla_model = PaliGemmaForConditionalGeneration.from_pretrained(
            self.vla_id, quantization_config=bnb_config, device_map="auto"
        )
        torch.cuda.empty_cache()

        # --- 3. ROS 发布者 ---
        self.yolo_pub = self.create_publisher(Float32MultiArray, '/perception/yolo_bbox', 10)
        self.vla_pub = self.create_publisher(String, '/perception/vla_intent', 10)

        self.vla_prompt = "<image>What obstacle action is needed? Answer with one of: AVOID_LEFT, AVOID_RIGHT, SLOW_DOWN, STOP, CLEAR\n"
        self.vla_tick = 0
        self.lock = threading.Lock()  # 防止回调并发冲突

        # --- 4. 连接 CARLA 并挂载相机 ---
        self.client = carla.Client('localhost', 2000)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()
        self.camera = None
        self.setup_camera()

        self.get_logger().info(f'✅ 感知中心已启动 | Allocated: {torch.cuda.memory_allocated()/1e9:.2f}GB')

    def setup_camera(self):
        # 等待 hero 车辆生成
        hero = None
        while hero is None:
            for actor in self.world.get_actors().filter('vehicle.*'):
                if actor.attributes.get('role_name') == 'hero':
                    hero = actor
                    break
            if hero is None:
                self.get_logger().info('等待 hero 车辆...')
                import time; time.sleep(1)

        # 配置 RGB 相机
        bp = self.world.get_blueprint_library().find('sensor.camera.rgb')
        bp.set_attribute('image_size_x', '640')
        bp.set_attribute('image_size_y', '480')
        bp.set_attribute('sensor_tick', '0.1')  # 10Hz

        spawn_point = carla.Transform(carla.Location(x=2.0, z=1.5))
        self.camera = self.world.spawn_actor(bp, spawn_point, attach_to=hero)

        # 关键：注册图像回调，CARLA 每帧调用一次
        self.camera.listen(lambda image: self.carla_image_callback(image))
        self.get_logger().info('✅ CARLA 相机已挂载并开始推流')

    def carla_image_callback(self, image):
        # 防止并发（CARLA 回调在独立线程）
        if not self.lock.acquire(blocking=False):
            return  # 上一帧还没处理完就跳过
        try:
            # CARLA 图像转 numpy (BGRA → RGB)
            array = np.frombuffer(image.raw_data, dtype=np.uint8)
            array = array.reshape((image.height, image.width, 4))
            cv_img = array[:, :, :3][:, :, ::-1].copy()  # BGRA→RGB

            self._process(cv_img)
        finally:
            self.lock.release()

    @torch.inference_mode()
    def _process(self, cv_img):
        # --- A. YOLO 推理（每帧）---
        yolo_results = self.yolo.predict(source=cv_img, device=0, verbose=False, max_det=5)
        if len(yolo_results) > 0 and len(yolo_results[0].boxes) > 0:
            box = yolo_results[0].boxes[0]
            xywh = box.xywh[0].cpu().numpy()
            yolo_msg = Float32MultiArray()
            # rel_x 正值=目标偏左，负值=目标偏右
            yolo_msg.data = [
                float((320 - xywh[0]) / 100),
                float((480 - xywh[1]) / 100),
                0.0,
                float(xywh[2]),
                float(xywh[3]),
                0.0
            ]
            self.yolo_pub.publish(yolo_msg)
            self.get_logger().info(f'YOLO 检测: rel_x={yolo_msg.data[0]:.2f} w={xywh[2]:.0f}')

        # --- B. VLA 推理（降频 1Hz）---
        self.vla_tick += 1
        if self.vla_tick % 10 == 0:
            pil_img = PILImage.fromarray(cv_img)
            inputs = self.vla_processor(
                text=self.vla_prompt, images=pil_img, return_tensors="pt"
            ).to("cuda")
            input_len = inputs["input_ids"].shape[-1]

            output = self.vla_model.generate(**inputs, max_new_tokens=5, do_sample=False)
            intent = self.vla_processor.decode(
                output[0][input_len:], skip_special_tokens=True
            ).strip()

            vla_msg = String()
            vla_msg.data = intent if intent else "CLEAR"
            self.vla_pub.publish(vla_msg)

            alloc = torch.cuda.memory_allocated() / 1e9
            res = torch.cuda.memory_reserved() / 1e9
            self.get_logger().info(
                f'意图: {vla_msg.data} | Allocated: {alloc:.2f}G | Reserved: {res:.2f}G'
            )

    def destroy_node(self):
        # 退出时清理 CARLA 传感器
        if self.camera is not None:
            self.camera.stop()
            self.camera.destroy()
        super().destroy_node()

def main():
    rclpy.init()
    node = PerceptionHubNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()