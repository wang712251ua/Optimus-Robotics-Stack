import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray
from cv_bridge import CvBridge
import message_filters
import numpy as np
from ultralytics import YOLO
import json

# ==============================================================================
# gz_yolo_perception_node_v2.py
# 职责：
#   1. 订阅RGB+深度图（时间同步）
#   2. YOLO推理，获取bbox
#   3. 3D投影计算（针孔相机模型）
#   4. 估算障碍物真实物理半径（由bbox尺寸+深度推算）
#   5. 按距离排序（最近优先）
#   6. 发布 /perception/yolo_3d_obstacles 供StateBuilder_v3使用
#
# 发布格式: [count, dx,dy,dz,conf,radius, ...] stride=5
#   dx     = 前后距离（X轴正值=前方）
#   dy     = 左右偏移（Y轴正值=左侧）
#   dz     = 高度（Z轴正值=上方）
#   conf   = YOLO置信度 0~1
#   radius = 障碍物估算物理半径(m)
#
# 坐标系：机器人底盘坐标系（X-前, Y-左, Z-上）
# 内参坐标系：320×240（Gazebo内部渲染分辨率，upscale到640×480输出）
# ==============================================================================

class GzYoloPerceptionNodeV2(Node):
    def __init__(self):
        super().__init__('gz_yolo_perception_node_v2')
        self.bridge = CvBridge()
        self.model = YOLO('yolov8n.pt')

        # 订阅RGB和深度图，时间同步
        self.rgb_sub = message_filters.Subscriber(self, Image, '/rgbd_camera/image')
        self.depth_sub = message_filters.Subscriber(self, Image, '/rgbd_camera/depth_image')
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub], 10, 0.1)
        self.ts.registerCallback(self.sync_callback)

        # 发布3D障碍物数据给StateBuilder_v3
        # 格式: [count, dx,dy,dz,conf,radius, ...] stride=5
        self.obstacle_pub = self.create_publisher(
            Float32MultiArray, '/perception/yolo_3d_obstacles', 10)
        # 新增发布器
        self.image_coord_pub = self.create_publisher(
            Float32MultiArray, '/perception/yolo_image_coords', 10)

        # 传感器安装配置（参数化，未来换机器人只改这里）
        self.camera_forward_offset = 0.7   # 相机前向偏移(m)
        self.camera_height = 1.2            # 离地高度：0.325 + 0.175 + 0.7 = 1.2m

        # 相机内参（320×240坐标系）
        # Gazebo内部渲染320×240，upscale输出640×480，内参对应320×240
        self.fx, self.fy = 277.0, 277.0
        self.cx, self.cy = 160.0, 120.0

        # ── JSON数据采集（保留功能，当前注释）
        # 持久化统一由trace_recorder负责，此处仅作备用
        # self.dataset_path = 'state_dataset.json'
        # self.data_buffer = []

        self.get_logger().info(
            '✅ GzYoloPerceptionNodeV2 已启动 | '
            '3D投影 + 半径估算 + 话题发布 | stride=5协议')
        self._last_cls_names = []   # 加在__init__末尾
        self.log_counter = 0
        

    # ── 深度提取 ──────────────────────────────────────────────────────────────

    def get_robust_depth(self, depth_map, u_320, v_240):
        """
        3×3中值深度滤波
        输入：320×240坐标系的像素坐标
        内部：自动×2转换到640×480深度图索引
        返回：中值深度(m)，无有效值时返回10.0
        """
        u_idx = int(u_320 * 2)  # 320→640
        v_idx = int(v_240 * 2)  # 240→480
        region = depth_map[
            max(0, v_idx - 1):min(479, v_idx + 2),
            max(0, u_idx - 1):min(639, u_idx + 2)
        ]
        valid_depths = region[np.isfinite(region)]
        return float(np.median(valid_depths)) if valid_depths.size > 0 else 10.0

    # ── 主回调 ────────────────────────────────────────────────────────────────

    def sync_callback(self, rgb_msg, depth_msg):
        frame    = self.bridge.imgmsg_to_cv2(rgb_msg,   "bgr8")
        depth_map = self.bridge.imgmsg_to_cv2(depth_msg, "32FC1")

        results = self.model.predict(
            source=frame, device=0, verbose=False, max_det=5, conf=0.5)

        # 每项: [dx_robot, dy_robot, dz_robot, conf, radius]
        detected_obstacles = []
        all_detections = []  # 所有检测，无距离限制
        current_cls_names = []

        if results and len(results[0].boxes) > 0:
            for b in results[0].boxes:
                # YOLO归一化坐标（相对640×480图像）
                u_norm = b.xywhn[0][0].item()  # 中心x，0~1
                v_norm = b.xywhn[0][1].item()  # 中心y，0~1
                w_norm = b.xywhn[0][2].item()  # 框宽，0~1
                h_norm = b.xywhn[0][3].item()  # 框高，0~1
                conf   = float(b.conf[0].item())
                cls_id    = int(b.cls[0].item())
                cls_name  = self.model.names[cls_id]
                all_detections.append([u_norm, v_norm, conf])
                current_cls_names.append(cls_name)

                # 转换到320×240内参坐标系
                u_320 = u_norm * 320
                v_240 = v_norm * 240

                # 鲁棒深度提取（3×3中值滤波）
                dz = self.get_robust_depth(depth_map, u_320, v_240)
                # 超出有效范围直接跳过，不记录这个障碍物
                if dz >= 10.0:
                    continue

                # 针孔相机模型：像素→相机坐标系
                dx_cam = (u_320 - self.cx) * dz / self.fx
                dy_cam = (v_240 - self.cy) * dz / self.fy

                # 坐标系转换：相机→机器人底盘（X-前, Y-左, Z-上）
                dx_robot = float(dz + self.camera_forward_offset)
                dy_robot = float(-dx_cam)
                dz_robot = float(-dy_cam + self.camera_height)

                # 估算障碍物真实物理半径
                # 真实尺寸 = 归一化尺寸 × 图像分辨率 × 深度 / 焦距
                # 注意：fx对应640×480，需用640/480而非320/240
                real_width  = w_norm * 640 * dz / self.fx
                real_height = h_norm * 480 * dz / self.fy
                # 取宽高中较大值的一半，保守估计确保安全裕量
                # radius = float(max(real_width, real_height) / 2.0)
                radius = float(real_width / 2.0)

                detected_obstacles.append(
                    [dx_robot, dy_robot, dz_robot, conf, radius])

        # 按前后距离升序（最近威胁排最前）
        detected_obstacles.sort(key=lambda x: x[0])
        # all_detections.sort(key=lambda x: x[1], reverse=True)  # v_norm越大越近，降序
        combined = list(zip(all_detections, current_cls_names))
        combined.sort(key=lambda x: x[0][1], reverse=True)
        all_detections       = [c[0] for c in combined]
        self._last_cls_names = [c[1] for c in combined]

        # ── 发布3D障碍物话题 ──────────────────────────────────────────────────
        # 格式: [count, dx,dy,dz,conf,radius, dx,dy,dz,conf,radius, ...] stride=5
        pub_data = [float(len(detected_obstacles))]
        for obs in detected_obstacles:
            pub_data.extend(obs)  # [dx, dy, dz, conf, radius]
        obstacle_msg = Float32MultiArray()
        obstacle_msg.data = pub_data
        self.obstacle_pub.publish(obstacle_msg)

        # 发布图像坐标（无距离限制）
        # 格式: [count, u_norm,v_norm,conf, ...] stride=3
        coord_data = [float(len(all_detections))]
        for det in all_detections:
            coord_data.extend(det)
        coord_msg = Float32MultiArray()
        coord_msg.data = coord_data
        self.image_coord_pub.publish(coord_msg)
        # 检查用，检查过后注释
        # self.get_logger().info(
        #     f'检测数:{int(pub_data[0])} | '
        #     + ' | '.join([
        #         f'obs{i+1}[dx={pub_data[1+i*5]:.2f} dy={pub_data[2+i*5]:.2f} '
        #         f'dz={pub_data[3+i*5]:.2f} conf={pub_data[4+i*5]:.2f} r={pub_data[5+i*5]:.2f}]'
        #         for i in range(int(pub_data[0]))
        #     ])
        # )
        self.log_counter += 1
        if self.log_counter % 10 == 0:  # 关键：每10帧(约1秒)才输出一次
            self.get_logger().info(
                f'检测数:{len(all_detections)} | '
                + ' | '.join([
                    f'obs{i+1}[cls={self._last_cls_names[i]} '
                    f'conf={all_detections[i][2]:.2f} '
                    f'u={all_detections[i][0]:.2f} v={all_detections[i][1]:.2f}]'
                    for i in range(len(all_detections))
                ])
            )

        # ── JSON数据采集（保留功能，当前注释）────────────────────────────────
        # 持久化统一由trace_recorder负责
        # snapshot = {
        #     "obs": {
        #         "robot_base": [0.0, 0.0, 0.0],
        #         "robot_links": [
        #             [0.1, 0.0, 0.2], [-0.1, 0.0, 0.2],
        #             [0.0, 0.1, 0.1], [0.0, -0.1, 0.1]
        #         ],
        #         "obstacles": [
        #             obs[:3] for obs in
        #             (detected_obstacles + [[0,0,0,0,0]] * 5)[:5]
        #         ],
        #         "goal": [5.0, 0.0, 0.0]
        #     },
        #     "timestamp": rgb_msg.header.stamp.sec +
        #                  rgb_msg.header.stamp.nanosec * 1e-9
        # }
        # self.data_buffer.append(snapshot)
        # if len(self.data_buffer) >= 50:
        #     self._save_to_json()

    # ── JSON保存（保留功能，当前注释）────────────────────────────────────────
    # def _save_to_json(self):
    #     with open(self.dataset_path, 'a') as f:
    #         for item in self.data_buffer:
    #             f.write(json.dumps(item) + '\n')
    #     self.get_logger().info(f'💾 已保存 {len(self.data_buffer)} 帧数据')
    #     self.data_buffer = []


def main():
    rclpy.init()
    rclpy.spin(GzYoloPerceptionNodeV2())
    rclpy.shutdown()


if __name__ == '__main__':
    main()
