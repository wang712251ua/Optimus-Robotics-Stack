import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
import cv2
from cv_bridge import CvBridge
import numpy as np

class DepthValidator(Node):
    def __init__(self):
        super().__init__('depth_validator')
        self.bridge = CvBridge()
        # 订阅深度图
        self.sub = self.create_subscription(
            Image, '/rgbd_camera/depth_image', self.depth_callback, 10)
        self.get_logger().info("🔍 深度验证器已启动，等待数据...")

    def depth_callback(self, msg):
        # 将 ROS Image 转换为 OpenCV 格式 (32FC1 代表 32位单通道浮点深度)
        depth_data = self.bridge.imgmsg_to_cv2(msg, desired_encoding='32FC1')
        
        # 获取图像中心点的深度值
        h, w = depth_data.shape
        center_dist = depth_data[h//2, w//2]
        
        # 打印调试信息
        if not np.isnan(center_dist):
            print(f"中心点距离障碍物: {center_dist:.2f} 米")
        
        # 可视化（归一化以便肉眼观察）
        depth_display = cv2.normalize(depth_data, None, 0, 255, cv2.NORM_MINMAX)
        cv2.imshow("Depth View", depth_display.astype(np.uint8))
        cv2.waitKey(1)

def main():
    rclpy.init()
    rclpy.spin(DepthValidator())
    rclpy.shutdown()

if __name__ == '__main__':
    main()