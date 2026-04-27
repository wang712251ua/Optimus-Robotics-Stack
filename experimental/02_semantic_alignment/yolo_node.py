import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
import carla
import cv2
import numpy as np
from ultralytics import YOLO

class YoloPerceptionNode(Node):
    def __init__(self):
        super().__init__('yolo_perception_node')
        self.publisher_ = self.create_publisher(Float32MultiArray, '/perception/yolo_bbox', 10)
        
        # 1. 初始化 YOLOv8n (预训练权重)
        self.model = YOLO('yolov8n.pt') 
        self.get_logger().info('YOLOv8n 已加载。')

        # 2. 连接 CARLA 并获取 Ego Vehicle
        self.client = carla.Client('localhost', 2000)
        self.world = self.client.get_world()
        self.vehicle = None
        while self.vehicle is None:
            vehicles = self.world.get_actors().filter('vehicle.*')
            if len(vehicles) > 0:
                self.vehicle = vehicles[0] # 锁定 Phase 1 生成的 Model 3
            else:
                self.get_logger().info('等待主车生成...')
                import time
                time.sleep(1)

        # 3. 挂载摄像头并订阅流
        self.setup_camera()

    def setup_camera(self):
        bp = self.world.get_blueprint_library().find('sensor.camera.rgb')
        bp.set_attribute('image_size_x', '640')
        bp.set_attribute('image_size_y', '480')
        bp.set_attribute('fov', '110')
        
        # 挂载在车头
        spawn_point = carla.Transform(carla.Location(x=2.0, z=1.5))
        self.camera = self.world.spawn_actor(bp, spawn_point, attach_to=self.vehicle)
        self.camera.listen(lambda image: self.image_callback(image))
        self.get_logger().info('摄像头已挂载并开始监听。')

    def image_callback(self, image):
        # 1. 转换 CARLA 图像为 OpenCV 格式
        array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
        array = np.reshape(array, (image.height, image.width, 4))
        frame = array[:, :, :3] # 去掉 Alpha 通道

        # 2. YOLO 推理 (限制最大检测数以节省 T4 资源)
        results = self.model.predict(source=frame, device=0, verbose=False, max_det=5)

        # 3. 提取最近目标的几何信息 (核心逻辑)
        if len(results) > 0 and len(results[0].boxes) > 0:
            # 获取置信度最高的 bbox
            box = results[0].boxes[0]
            xywh = box.xywh[0].cpu().numpy() # [center_x, center_y, width, height]
            
            # 简单的几何投影 (Phase 2 暂定方案：将像素偏移转为相对坐标)
            # 假设摄像头宽度 640, 中心点 320
            rel_x = (320 - xywh[0]) / 100.0 # 左右偏移
            rel_y = (480 - xywh[1]) / 100.0 # 上下偏移 (代表距离 proxy)
            
            msg = Float32MultiArray()
            # 格式：[rel_x, rel_y, rel_z(预留), width, height, depth(预留)]
            msg.data = [float(rel_x), float(rel_y), 0.0, float(xywh[2]), float(xywh[3]), 0.0]
            self.publisher_.publish(msg)

def main():
    rclpy.init()
    node = YoloPerceptionNode()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()