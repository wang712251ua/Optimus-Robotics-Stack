import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import message_filters
import numpy as np
from ultralytics import YOLO
import json

class GzYoloPerceptionNodeV2(Node):
    def __init__(self):
        super().__init__('gz_yolo_perception_node_v2')
        self.bridge = CvBridge()
        self.model = YOLO('yolov8n.pt') 
        
        # 订阅同步
        self.rgb_sub = message_filters.Subscriber(self, Image, '/rgbd_camera/image')
        self.depth_sub = message_filters.Subscriber(self, Image, '/rgbd_camera/depth_image')
        self.ts = message_filters.ApproximateTimeSynchronizer([self.rgb_sub, self.depth_sub], 10, 0.1)
        self.ts.registerCallback(self.sync_callback)

        # 内参校准 (320x240 尺度下的 fx=277.0, cx=160.0)
        self.fx, self.fy = 277.0, 277.0
        self.cx, self.cy = 160.0, 120.0
        
        self.dataset_path = 'state_dataset.json'
        self.data_buffer = []

    def get_robust_depth(self, depth_map, u, v):
        """提取 u,v 周围 3x3 区域的中值深度，过滤 inf/nan"""
        # 适配 640x480 的深度图索引
        u_idx, v_idx = int(u * 2), int(v * 2) 
        region = depth_map[max(0, v_idx-1):v_idx+2, max(0, u_idx-1):u_idx+2]
        # get_robust_depth 加边界保护
        region = depth_map[max(0, v_idx-1):min(479, v_idx+2),
                        max(0, u_idx-1):min(639, u_idx+2)]
        valid_depths = region[np.isfinite(region)]
        return np.median(valid_depths) if valid_depths.size > 0 else 10.0

    def sync_callback(self, rgb_msg, depth_msg):
        frame = self.bridge.imgmsg_to_cv2(rgb_msg, "bgr8")
        depth_map = self.bridge.imgmsg_to_cv2(depth_msg, "32FC1")
        results = self.model.predict(source=frame, device=0, verbose=False, max_det=5, conf=0.5)
        
        detected_obstacles = []

        if results and len(results[0].boxes) > 0:
            for b in results[0].boxes:
                u_norm, v_norm = b.xywhn[0][0].item(), b.xywhn[0][1].item()
                
                # 1. 鲁棒深度提取
                u_320, v_240 = u_norm * 320, v_norm * 240
                dz = self.get_robust_depth(depth_map, u_320, v_240)
                
                # 2. 投影计算 (相机系)
                dx_cam = (u_320 - self.cx) * dz / self.fx
                dy_cam = (v_240 - self.cy) * dz / self.fy
                
                # 3. 坐标系转换 (映射至 Robot Base: X-前, Y-左, Z-上)
                # 相机向前偏移 0.2m, 高度 0.5m
                dx_robot = float(dz + 0.2)
                dy_robot = float(-dx_cam) 
                # dz_robot = float(-dy_cam + 0.5)
                dz_robot = float(-dy_cam + 0.825)   # 0.325车+0.5
                
                detected_obstacles.append([dx_robot, dy_robot, dz_robot])

        # 4. 核心：按距离排序 (最近的排在前面)
        detected_obstacles.sort(key=lambda x: x[0]) 

        # 5. 封装 N=11 协议快照
        snapshot = {
            "obs": {
                "robot_base": [0.0, 0.0, 0.0],
                "robot_links": [[0.1, 0.0, 0.2], [-0.1, 0.0, 0.2], [0.0, 0.1, 0.1], [0.0, -0.1, 0.1]],
                "obstacles": (detected_obstacles + [[0.0, 0.0, 0.0]] * 5)[:5],
                "goal": [5.0, 0.0, 0.0]
            },
            # "timestamp": rgb_msg.header.stamp.sec
            "timestamp": rgb_msg.header.stamp.sec + rgb_msg.header.stamp.nanosec * 1e-9
        }

        self.data_buffer.append(snapshot)
        if len(self.data_buffer) >= 50: self.save_to_json()

    def save_to_json(self):
        with open(self.dataset_path, 'a') as f:
            for item in self.data_buffer:
                f.write(json.dumps(item) + '\n')
        self.get_logger().info(f'💾 已保存 {len(self.data_buffer)} 帧有序空间数据')
        self.data_buffer = []

def main():
    rclpy.init()
    rclpy.spin(GzYoloPerceptionNodeV2())
    rclpy.shutdown()
    
if __name__ == '__main__':
    main()