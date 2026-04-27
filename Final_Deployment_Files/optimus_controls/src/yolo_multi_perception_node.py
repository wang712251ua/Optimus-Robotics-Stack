import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
import carla
import numpy as np
from ultralytics import YOLO
import time  # 确保导入，防止卡死

class YoloMultiNode(Node):
    def __init__(self):
        super().__init__('yolo_multi_node')
        
        self.pub = self.create_publisher(Float32MultiArray, '/perception/yolo_multi_bbox', 10)
        
        self.model = YOLO('yolov8n.pt')
        
        self.client = carla.Client('localhost', 2000)
        self.client.set_timeout(10.0)
        
        self.world = self.client.get_world()
        
        self.hero = self._find_hero()
        
        self.img_w, self.img_h = 640, 480
        self.sensor = None
        self._setup_sensor()
        
        self.get_logger().info('🚀 YOLO 多体感知节点已就绪')

    def _find_hero(self):
        while True:
            for actor in self.world.get_actors().filter('vehicle.*'):
                if actor.attributes.get('role_name') == 'hero':
                    return actor
            self.get_logger().info('等待 hero 车辆...')  # 可选，方便调试
            time.sleep(1)

    def _setup_sensor(self):
        bp = self.world.get_blueprint_library().find('sensor.camera.rgb')
        bp.set_attribute('image_size_x', str(self.img_w))
        bp.set_attribute('image_size_y', str(self.img_h))
        self.sensor = self.world.spawn_actor(
            bp, carla.Transform(carla.Location(x=2.0, z=1.5)), attach_to=self.hero)
        self.sensor.listen(self._callback)

    # ... (其他初始化代码保持不变)

    def _callback(self, image):
        # 1. 图像格式转换
        array = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((self.img_h, self.img_w, 4))
        frame = array[:, :, :3] 

        # 2. 推理：显式设定 conf=0.5
        results = self.model.predict(source=frame, device=0, verbose=False, max_det=5, conf=0.5)

        msg = Float32MultiArray()
        data = []
        
        if results and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            # 按 y 坐标排序（从大到小），即从近到远排序
            sorted_indices = np.argsort(boxes.xywh[:, 1].cpu().numpy())[::-1]
            
            data.append(float(len(boxes))) # n: 目标数量
            
            for idx in sorted_indices:
                b = boxes[idx]
                raw = b.xywh[0].cpu().numpy()
                cls = float(b.cls[0].cpu().numpy()) # 新增：获取类别 ID
                conf = float(b.conf[0].cpu().numpy()) # 获取置信度
                
                # 数据结构：[x, y, w, h, conf] 步长为 5
                data.extend([
                    cls,
                    raw[0] / self.img_w, 
                    raw[1] / self.img_h, 
                    raw[2] / self.img_w, 
                    raw[3] / self.img_h,
                    conf
                ])
        else:
            data.append(0.0)
        
        msg.data = data
        self.pub.publish(msg)

    def destroy_node(self):
        if self.sensor:
            self.sensor.stop()
            self.sensor.destroy()
            self.get_logger().info('🗑️ 传感器已清理')
        super().destroy_node()

def main():
    rclpy.init()
    node = YoloMultiNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
if __name__ == '__main__':
    main()