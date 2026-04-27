import rclpy
from rclpy.node import Node
from optimus_interfaces.msg import OptimusState
from std_msgs.msg import Float32MultiArray, Int8MultiArray
from nav_msgs.msg import Odometry
from tactile_processor import TactileProcessor
import math

# ==============================================================================
# StateBuilder_v3.py
# 针对 Gazebo 环境，与 StateBuilder_v2（CARLA）并列，按需选择运行
#
# 与 v2 的核心区别：
#   1. 不依赖 CARLA API，改用 Gazebo 里程计获取速度/航向
#   2. 感知数据来源改为 /perception/yolo_3d_obstacles（已含3D坐标+conf+radius）
#      不重复做3D投影计算，gz_yolo_perception_node_v2 是唯一计算点
#   3. 新增 obstacle_3d_data 字段填充（stride=5协议）
#   4. yolo_multi_data 填0（Gazebo模式不使用2D bbox格式）
#
# 数据宪法遵守：
#   A类（RL可见）：robot_velocity, robot_heading, bbox_relative_position,
#                  depth_or_distance, tactile_embedding, collision_proximity_flag,
#                  yolo_multi_data, obstacle_3d_data
#   B类（RL不可见）：depth_prediction_target, intrinsic_reward
#   C类（元数据）：instruction_id, vla_grid_occupancy, sim_source_flag,
#                  vla_intent_t, meta_instruction_slot, instruction_embedding
#
# 发布频率：10Hz（与v2相同）
# ==============================================================================

class StateBuilderV3(Node):
    def __init__(self):
        super().__init__('state_builder_v3')

        # 发布器（与v2相同话题，两者不同时运行）
        self.publisher_ = self.create_publisher(OptimusState, 'optimus_state', 10)
        self.processor = TactileProcessor()

        # 传感器安装配置（参数化，未来换机器人只改这里）
        self.camera_forward_offset = 0.2   # 相机前向偏移(m)
        self.camera_height = 0.825         # 相机离地高度 = 车底盘0.325 + 相机局部z0.5

        # 状态缓存
        self.latest_vla_embedding = []
        self.latest_obstacles_3d  = []   # 来自gz_yolo，stride=5，已排序
        self.latest_vla_grid      = [0] * 9
        self.latest_vla_hint      = 0
        self.latest_odom          = None
        self.latest_image_coords = []  # 新增缓存

        # 订阅器（Gazebo模式，不依赖CARLA API）

        # 核心：订阅gz_yolo已算好的3D障碍物，不重复计算
        # 格式: [count, dx,dy,dz,conf,radius, ...] stride=5，已按距离排序
        self.obstacle_sub = self.create_subscription(
            Float32MultiArray,
            '/perception/yolo_3d_obstacles',
            self.obstacle_callback, 10)
        
        # 新增订阅
        self.image_coord_sub = self.create_subscription(
            Float32MultiArray,
            '/perception/yolo_image_coords',
            self.image_coord_callback, 10)

        # VLA网格（与v2相同）
        self.vla_grid_sub = self.create_subscription(
            Int8MultiArray,
            '/perception/vla_grid_occupancy',
            self.vla_grid_callback, 10)

        self.robot_model_name = 'vehicle_blue'  # 未来换机器人只改这里
        # Gazebo里程计（替代v2的CARLA vehicle API）
        self.odom_sub = self.create_subscription(
            Odometry,
            f'/model/{self.robot_model_name}/odometry',
            self.odom_callback, 10)

        # 10Hz定时发布（与v2相同）
        self.timer = self.create_timer(0.1, self.timer_callback)

        self.get_logger().info(
            '✅ StateBuilder_v3 已启动 | '
            'Gazebo模式 | 3D感知 + 语义审计 | stride=5协议')

    # ── 回调函数 ──────────────────────────────────────────────────────────────

    def obstacle_callback(self, msg):
        """
        接收gz_yolo已算好的3D障碍物数据
        格式: [count, dx,dy,dz,conf,radius, ...] stride=5
        直接缓存，不重复做任何计算
        """
        data = list(msg.data)
        if len(data) < 1:
            self.latest_obstacles_3d = []
            return
        count = int(data[0])
        obstacles = []
        for i in range(count):
            idx = 1 + i * 5
            if idx + 4 < len(data):
                # [dx, dy, dz, conf, radius]
                obstacles.append([
                    data[idx],     # dx：前后距离
                    data[idx + 1], # dy：左右偏移
                    data[idx + 2], # dz：高度
                    data[idx + 3], # conf：置信度
                    data[idx + 4]  # radius：物理半径
                ])
        self.latest_obstacles_3d = obstacles  # 已由gz_yolo按距离排序
    
    def image_coord_callback(self, msg):
        data = list(msg.data)
        if len(data) < 1:
            self.latest_image_coords = []
            return
        count = int(data[0])
        coords = []
        for i in range(count):
            idx = 1 + i * 3
            if idx + 2 <= len(data):
                coords.append([data[idx], data[idx+1], data[idx+2]])
        self.latest_image_coords = coords

    def vla_grid_callback(self, msg):
        if len(msg.data) == 9:
            self.latest_vla_grid = list(msg.data)

    def odom_callback(self, msg):
        self.latest_odom = msg

    # ── 工具函数 ──────────────────────────────────────────────────────────────

    def _get_velocity_and_heading(self):
        """
        从Gazebo里程计提取速度和航向角
        替代v2的 vehicle.get_velocity() 和 get_transform().rotation.yaw
        """
        if self.latest_odom is None:
            return 0.0, 0.0
        v = self.latest_odom.twist.twist.linear
        velocity = float(math.sqrt(v.x**2 + v.y**2 + v.z**2))
        # 四元数转Yaw（与v2的yaw含义相同）
        q = self.latest_odom.pose.pose.orientation
        heading = float(math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y**2 + q.z**2)
        ))
        return velocity, heading

    def _get_grid_index(self, x, y):
        """将归一化坐标(0~1)映射到0~8九宫格索引（与v2相同）"""
        col = max(0, min(2, int(x * 3)))
        row = max(0, min(2, int(y * 3)))
        return row * 3 + col

    # ── 主发布回调 ────────────────────────────────────────────────────────────

    def timer_callback(self):
        msg = OptimusState()

        # ── A类：Observation Fields（RL可见）─────────────────────────────────

        # 速度与航向（来自Gazebo里程计）
        msg.robot_velocity, msg.robot_heading = self._get_velocity_and_heading()

        # obstacle_3d_data（新增字段，Gazebo专用）
        # 格式: [count, dx,dy,dz,conf,radius, ...] stride=5
        # 直接透传gz_yolo的数据，不做任何修改
        if self.latest_obstacles_3d:
            obs_data = [float(len(self.latest_obstacles_3d))]
            for obs in self.latest_obstacles_3d[:5]:
                obs_data.extend(obs)  # [dx, dy, dz, conf, radius]
            msg.obstacle_3d_data = obs_data
        else:
            msg.obstacle_3d_data = [0.0]

        # yolo_multi_data（Gazebo模式填空，保持宪法兼容）
        # CARLA模式由v2填充，Gazebo模式数据在obstacle_3d_data
        msg.yolo_multi_data = []

        # 宪法兼容：最近障碍物填入旧字段（与v2相同逻辑）
        if self.latest_obstacles_3d:
            nearest = self.latest_obstacles_3d[0]
            msg.bbox_relative_position = [nearest[0], nearest[1], nearest[2]]
            msg.bbox_size              = [nearest[4], 0.0, 0.0]  # radius放入size[0]
            msg.depth_or_distance      = nearest[0]              # 前后距离即深度
        else:
            msg.bbox_relative_position = [0.0, 0.0, 0.0]
            msg.bbox_size              = [0.0, 0.0, 0.0]
            msg.depth_or_distance      = 0.0

        # 触觉数据（与v2相同，dummy占位，待真实传感器接入）
        dummy_imu  = [0.0, 0.0, 9.8]
        dummy_baro = 165.0
        msg.tactile_embedding       = self.processor.process(dummy_imu, dummy_baro)
        msg.collision_proximity_flag = False

        # ── B类：Supervision / Target Fields（RL不可见）──────────────────────
        msg.depth_prediction_target = [0.0] * 5
        msg.intrinsic_reward        = 0.0

        # ── C类：Metadata / Context Fields───────────────────────────────────
        msg.instruction_id        = 1
        msg.vla_grid_occupancy    = self.latest_vla_grid
        msg.sim_source_flag       = True   # Gazebo来源标识
        msg.vla_intent_t          = self.latest_vla_hint
        msg.instruction_embedding = self.latest_vla_embedding

        # 双轨对齐审计（与v2逻辑相同，基于3D坐标归一化后对比VLA网格）
        # slot[0]: 物理-语义一致性标志（1.0=一致，-1.0=语义漏检）
        if self.latest_image_coords:
            nearest_img = self.latest_image_coords[0]
            u_norm, v_norm = nearest_img[0], nearest_img[1]
            grid_idx = self._get_grid_index(u_norm, v_norm)
            msg.meta_instruction_slot[0] = (
                1.0 if self.latest_vla_grid[grid_idx] == 1 else -1.0)
        stamp = self.get_clock().now()
        msg.timestamp = (stamp.nanoseconds * 1e-9)    
        self.publisher_.publish(msg)


def main():
    rclpy.init()
    node = StateBuilderV3()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
