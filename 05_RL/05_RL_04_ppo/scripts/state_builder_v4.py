#!/usr/bin/env python3
"""
state_builder.py
================
Phase5核心数据总线，整合所有传感器输入，发布OptimusState

运行方法（唯一入口）：
  python3 state_builder.py

依赖节点（需先启动）：
  - lidar_processor.py       → /perception/lidar_sectors, /perception/collision_flag
  - tactile_processor.py     → /perception/tactile_embedding
  - vla_grid_node_gz.py      → /perception/vla_grid_occupancy
  - gz_yolo_perception_node  → /perception/yolo_3d_obstacles
  - ros_gz_bridge            → /model/vehicle_blue/odometry

【PPO观测向量（88维，顺序冻结）】
  [0:64]   gnn_features       GNN encoder输出
  [64:69]  depth_sectors      5扇区激光雷达距离
  [69:72]  goal_relative      目标相对坐标[dist/50, sin, cos]
  [72:75]  robot_state        [linear_v, heading, angular_v]
  [75:79]  tactile_embedding  [front, rear, left, right]（取[0:4]）
  [79:88]  vla_intent         九宫格占用图（9维）

【数据宪法】
  A类进PPO，B类仅监督/离线，C类仅日志/协议
  禁止将B/C类字段混入88维obs向量
"""

import math
import time
import sys
import os

import numpy as np
import torch
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32MultiArray, Bool
from sensor_msgs.msg import Image
from optimus_interfaces.msg import OptimusState
from tf2_msgs.msg import TFMessage

# 本地模块（与state_builder同目录）
sys.path.append(os.path.dirname(__file__))
from goal_manager import GoalManager

# GNN Encoder定义（直接从encoder_training导入，避免重复定义）
from encoder_training import GNNEncoder


# ==============================================================================
# 配置（不允许运行时修改）
# ==============================================================================

# GNN encoder权重路径
ENCODER_PATH   = os.path.join(os.path.dirname(__file__),
                               './', 'encoder_gnn_v2.pth')
ENCODER_DEVICE = torch.device('cpu')   # 推理用CPU，不占GPU显存

# VLA超时熔断（超过此时间无新信号，强制输出全零）
VLA_TIMEOUT_SEC = 3.0

# 激光雷达碰撞预警阈值（与lidar_processor.py一致）
DANGER_THRESHOLD = 1.0   # 米

# 发布频率
PUBLISH_HZ = 10.0

# 初始目标点（Phase5默认，xAI项目通过goal_manager.update()修改）
INITIAL_GOAL = (0.0, 0.0) # 改为 (0,0)，配合握手逻辑杜绝 5.0m 起步错误

# obs维度（严格检查用）
OBS_DIM = 88


# ==============================================================================
# StateBuilder节点
# ==============================================================================

class StateBuilder(Node):

    def __init__(self):
        super().__init__('state_builder')

        # ── GNN Encoder初始化 ─────────────────────────────────────────────────
        self._encoder = GNNEncoder().to(ENCODER_DEVICE)
        encoder_path  = os.path.abspath(ENCODER_PATH)
        if os.path.exists(encoder_path):
            self._encoder.load_state_dict(
                torch.load(encoder_path,
                           map_location=ENCODER_DEVICE,
                           weights_only=True))
            self._encoder.eval()
            self.get_logger().info(f'✅ GNN encoder已加载: {encoder_path}')
        else:
            self.get_logger().warn(
                f'⚠️  encoder权重不存在: {encoder_path}，gnn_features将全零')
            self._encoder = None

        # ── GoalManager ───────────────────────────────────────────────────────
        self.goal_manager = GoalManager(initial_goal=INITIAL_GOAL)

        # ── 传感器数据缓存（带时间戳用于超时检测）────────────────────────────
        self._buf = {
            'odom':     None,   # Odometry
            'sectors':  [1.0] * 5,   # 5扇区距离，初始1.0=无障碍
            'danger':   False,
            'tactile':  [0.0] * 16,  # 16维触觉，初始全零
            'vla':      [0] * 9,     # 九宫格，初始全零
            'vla_time': 0.0,         # VLA最后更新时间（超时熔断用）
            'obstacles_3d': [],      # YOLO 3D障碍物列表
            'yolo_raw': [],          # 原始YOLO检测（C类日志用）
            'bci_active': False,
            'bci_signal': [0.0, 0.0],
        }

        # 里程计偏移（episode复位用）
        self._odom_raw_x    = 0.0
        self._odom_raw_y    = 0.0
        self._odom_offset_x = 0.0
        self._odom_offset_y = 0.0
        self._world_x   = 0.0
        self._world_y   = 0.0
        self._world_yaw = 0.0

        # ── 发布者 ────────────────────────────────────────────────────────────
        self._pub = self.create_publisher(OptimusState, '/optimus_state', 10)

        # ── 订阅者 ────────────────────────────────────────────────────────────
        qos_be = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5
        )

        # 里程计（速度+位姿）
        self.create_subscription(
            Odometry,
            '/model/vehicle_blue/odometry',
            self._odom_cb, qos_be)

        # 激光雷达扇区距离
        self.create_subscription(
            Float32MultiArray,
            '/perception/lidar_sectors',
            self._sectors_cb, 10)

        # 碰撞预警flag（lidar_processor副产物，C类日志用）
        self.create_subscription(
            Bool,
            '/perception/collision_flag',
            self._danger_cb, 10)

        # 触觉embedding
        self.create_subscription(
            Float32MultiArray,
            '/perception/tactile_embedding',
            self._tactile_cb, 10)

        # VLA九宫格（1-2Hz异步，带超时熔断）
        from std_msgs.msg import Int8MultiArray
        self.create_subscription(
            Int8MultiArray,
            '/perception/vla_grid_occupancy',
            self._vla_cb, 10)

        # YOLO 3D障碍物（stride=5协议）
        self.create_subscription(
            Float32MultiArray,
            '/perception/yolo_3d_obstacles',
            self._obstacles_cb, 10)

        # ── 定时发布（10Hz）──────────────────────────────────────────────────
        self._frame_id = 0
        self.create_timer(1.0 / PUBLISH_HZ, self._publish)

        self.get_logger().info(
            f'✅ StateBuilder已启动 | obs={OBS_DIM}维 | '
            f'goal={INITIAL_GOAL} | {PUBLISH_HZ}Hz'
        )

        # xAI goal接口：接收外部goal更新 [x, y]
        self.create_subscription(
            Float32MultiArray,
            '/interface/xai_goal',
            self._xai_goal_cb, 10)

        # BCI接管接口：接收BCI信号 [active(1.0=True), linear_x, angular_z]
        self.create_subscription(
            Float32MultiArray,
            '/interface/bci_signal',
            self._bci_cb, 10)
        
        # 里程计复位接口（collect_expert.py 在每次 episode 结束后调用）
        self.create_subscription(
            Bool,
            '/interface/reset_odom',
            self._reset_odom_cb, 10)
        
        self._heading_offset = 0.0   # episode 开始时的 heading，用于归零
        self.create_subscription(
            TFMessage,
            '/world/diff_drive/pose/info',
            self._world_pose_cb, 10)

    # ══════════════════════════════════════════════════════════════════════════
    # 传感器回调
    # ══════════════════════════════════════════════════════════════════════════

    def _odom_cb(self, msg: Odometry):
        self._buf['odom'] = msg
        self._odom_raw_x = msg.pose.pose.position.x
        self._odom_raw_y = msg.pose.pose.position.y
    
    def _world_pose_cb(self, msg: TFMessage):
        for transform in msg.transforms:
            if transform.child_frame_id == 'vehicle_blue':
                self._world_x = transform.transform.translation.x
                self._world_y = transform.transform.translation.y
                q = transform.transform.rotation
                self._world_yaw = math.atan2(
                    2.0 * (q.w * q.z + q.x * q.y),
                    1.0 - 2.0 * (q.y**2 + q.z**2)
                )
                return

    def _sectors_cb(self, msg: Float32MultiArray):
        if len(msg.data) == 5:
            self._buf['sectors'] = list(msg.data)

    def _danger_cb(self, msg):
        self._buf['danger'] = bool(msg.data)

    def _tactile_cb(self, msg: Float32MultiArray):
        if len(msg.data) == 16:
            self._buf['tactile'] = list(msg.data)

    def _vla_cb(self, msg):
        if len(msg.data) == 9:
            self._buf['vla']      = list(msg.data)
            self._buf['vla_time'] = time.time()

    def _obstacles_cb(self, msg: Float32MultiArray):
        """
        解析stride=5协议：[count, dx,dy,dz,conf,radius, ...]
        最多保留5个障碍物（graph_constructor_v2节点数限制）
        """
        data = list(msg.data)
        if len(data) < 1:
            self._buf['obstacles_3d'] = []
            return
        count     = int(data[0])
        obstacles = []
        for i in range(min(count, 5)):
            idx = 1 + i * 5
            if idx + 4 < len(data):
                obstacles.append({
                    'dx':     data[idx],
                    'dy':     data[idx + 1],
                    'dz':     data[idx + 2],
                    'conf':   data[idx + 3],
                    'radius': data[idx + 4],
                })
        self._buf['obstacles_3d'] = obstacles
        # C类原始日志（完整保留，不截断）
        self._buf['yolo_raw'] = data
    
    def _xai_goal_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 2:
            self.goal_manager.update(msg.data[0], msg.data[1])
            self.get_logger().info(
                f'xAI goal更新: ({msg.data[0]:.1f}, {msg.data[1]:.1f})')

    def _bci_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 3:
            self._buf['bci_active'] = msg.data[0] > 0.5
            self._buf['bci_signal'] = [float(msg.data[1]), float(msg.data[2])]

    # ══════════════════════════════════════════════════════════════════════════
    # GNN推理
    # ══════════════════════════════════════════════════════════════════════════

    def _run_gnn(self, velocity: float) -> np.ndarray:
        """
        调用graph_constructor_v2构建图，GNN encoder推理，返回64维特征。
        encoder不存在或推理失败时返回全零（系统降级运行）。
        """
        if self._encoder is None:
            return np.zeros(64, dtype=np.float32)

        try:
            obs_dict = {
                'velocity':     velocity,
                'obstacles_3d': self._buf['obstacles_3d'],
            }
            # 调用graph_constructor_v2构建节点特征和边
            from graph_constructor_v2 import _build_node_features, _build_edges
            node_feat  = _build_node_features(obs_dict)        # (10, 8)
            edge_index, edge_attr = _build_edges(node_feat)    # (2,E), (E,3)

            # 转tensor，batch_size=1
            nf = torch.tensor(node_feat,  dtype=torch.float32).unsqueeze(0)
            ei = torch.tensor(edge_index, dtype=torch.long)
            ea = torch.tensor(edge_attr,  dtype=torch.float32)

            with torch.no_grad():
                z = self._encoder.encode(
                    node_feat  = nf,
                    edge_idx   = ei,
                    edge_attr  = ea,
                    batch_size = 1
                )   # (1, 64)
            return z.squeeze(0).numpy()   # (64,)

        except Exception as e:
            self.get_logger().warn(f'GNN推理失败: {e}，使用全零')
            return np.zeros(64, dtype=np.float32)

    # ══════════════════════════════════════════════════════════════════════════
    # 里程计解析
    # ══════════════════════════════════════════════════════════════════════════

    def _reset_odom_cb(self, msg: Bool):
        self.get_logger().info('🔄 Reset信号收到（world pose直接使用，无需处理）')

    def _parse_odom(self):
        odom = self._buf['odom']
        if odom is None:
            return 0.0, 0.0, 0.0, 0.0, 0.0

        vx = odom.twist.twist.linear.x
        vy = odom.twist.twist.linear.y
        linear_v = math.sqrt(vx**2 + vy**2)
        angular_v = odom.twist.twist.angular.z

        return (self._world_x, self._world_y,
                linear_v, self._world_yaw, angular_v)

    # ══════════════════════════════════════════════════════════════════════════
    # 主发布回调（10Hz）
    # ══════════════════════════════════════════════════════════════════════════

    def _publish(self):
        self._frame_id += 1
        now = self.get_clock().now()
        msg = OptimusState()

        # ── 里程计解析 ────────────────────────────────────────────────────────
        robot_x, robot_y, linear_v, heading, angular_v = self._parse_odom()

        # ── VLA超时熔断 ───────────────────────────────────────────────────────
        # 超过3秒无新VLA信号，强制全零，防止过期语义误导PPO
        vla_data = self._buf['vla']
        # if time.time() - self._buf['vla_time'] > VLA_TIMEOUT_SEC:
        #     vla_data = [0] * 9
        vla_data = [0] * 9

        # ══════════════════════════════════════════════════════════════════════
        # A类：Observation Fields（88维PPO obs）
        # ══════════════════════════════════════════════════════════════════════

        # [0:64] GNN特征
        gnn_features = self._run_gnn(velocity=linear_v)
        msg.gnn_features = gnn_features.tolist()

        # [64:69] 激光雷达5扇区
        msg.depth_sectors = self._buf['sectors']

        # [69:72] 目标相对向量
        goal_rel = self.goal_manager.get_relative(robot_x, robot_y, heading)
        msg.goal_relative = goal_rel.tolist()

        # [72:75] 运动状态
        msg.robot_state = [linear_v, heading / math.pi, angular_v]

        # [75:79] 触觉（取前4位，后12位为占位零）
        msg.tactile_embedding = self._buf['tactile']   # 存16维

        # [79:88] VLA九宫格
        msg.vla_intent = vla_data

        # 时间戳
        msg.timestamp = now.nanoseconds * 1e-9

        # ══════════════════════════════════════════════════════════════════════
        # B类：Target Fields（不进PPO，仅监督/离线）
        # ══════════════════════════════════════════════════════════════════════

        # depth_prediction_target：下一帧发布时更新（当前帧sectors作为上帧target）
        # Phase5简化：直接存当前sectors作为占位，World Model训练时再细化
        msg.depth_prediction_target = self._buf['sectors']

        # intrinsic_reward：实时运行时为0，DeepSeek离线回填
        msg.intrinsic_reward = 0.0

        # ══════════════════════════════════════════════════════════════════════
        # C类：Meta Fields（日志/协议/接口预留）
        # ══════════════════════════════════════════════════════════════════════

        msg.sim_source_flag = True

        # xAI接口（Phase5默认值）
        msg.xai_target_class      = ''
        msg.xai_search_direction  = 0
        msg.task_status           = 'searching'

        # GoalManager状态
        gx, gy = self.goal_manager.get_goal_world()
        msg.current_goal   = [gx, gy]
        msg.goal_updated   = self.goal_manager.pop_updated_flag()

        # BCI接口（Phase5默认值）
        # msg.bci_active_flag      = False
        # msg.bci_override_signal  = [0.0, 0.0]
        msg.bci_active_flag     = self._buf['bci_active']
        msg.bci_override_signal = self._buf['bci_signal']
        msg.bci_uncertainty      = 0.0

        # 原始YOLO数据（完整保留供xAI读取）
        msg.yolo_raw_detections = self._buf['yolo_raw']

        # instruction占位（Phase5禁止读写）
        msg.instruction_embedding = [0.0] * 128
        msg.instruction_id        = 0

        # DeepSeek修正插槽（Phase5全零，Inactive）
        msg.meta_instruction_slot = [0.0] * 128

        # 发布
        self._pub.publish(msg)

        # ── 调试日志（每50帧）────────────────────────────────────────────────
        if self._frame_id % 50 == 0:
            gx, gy   = self.goal_manager.get_goal_world()
            dist_raw = math.sqrt(
                (gx - robot_x)**2 + (gy - robot_y)**2)
            tactile4 = self._buf['tactile'][:4]
            self.get_logger().info(
                f'[#{self._frame_id}] '
                f'goal_dist={dist_raw:.1f}m | '
                f'sectors_min={min(self._buf["sectors"]):.2f} | '
                f'tactile={tactile4} | '
                f'vla={vla_data} | '
                f'obs={len(self._buf["obstacles_3d"])}个障碍'
            )


# ==============================================================================
# 主程序
# ==============================================================================

def main(args=None):
    rclpy.init(args=args)
    node = StateBuilder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
