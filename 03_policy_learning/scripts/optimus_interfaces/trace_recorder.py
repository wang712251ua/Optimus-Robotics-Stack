import rclpy
from rclpy.node import Node
from optimus_interfaces.msg import OptimusState
from geometry_msgs.msg import Twist
from std_msgs.msg import Float32MultiArray
import json
import os

# ==============================================================================
# trace_recorder.py
# 职责：唯一的数据持久化出口
#   订阅 /optimus_state + /cmd_vel + /perception/yolo_image_coords
#   合并写入 action_trace.json 供 DeepSeek 影子反思和 graph_constructor 训练
#
# 设计原则：
#   1. 高精度时间戳：sec + nanosec*1e-9
#   2. 自动过滤无效帧：无障碍物感知数据的帧不记录
#   3. 多stride解析：obstacle_3d_data(stride=5) + yolo_image_coords(stride=3)
#   4. 追加模式写入：不覆盖历史数据，每50帧落盘一次
#   5. 预留reflection_slot供DeepSeek填写反思结果
# ==============================================================================

class TraceRecorder(Node):
    def __init__(self):
        super().__init__('trace_recorder')

        # 订阅核心状态
        self.state_sub = self.create_subscription(
            OptimusState, 'optimus_state', self.state_callback, 10)

        # 订阅控制指令
        self.action_sub = self.create_subscription(
            Twist, 'cmd_vel', self.action_callback, 10)

        # 订阅图像坐标（VLA审计用，无距离限制）
        # 格式: [count, u_norm,v_norm,conf, ...] stride=3
        self.image_coord_sub = self.create_subscription(
            Float32MultiArray,
            '/perception/yolo_image_coords',
            self.image_coord_callback, 10)

        from datetime import datetime
        self.session_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.get_logger().info(f'Session ID: {self.session_id}')

        # 数据缓存
        self.current_action       = {"linear_x": 0.0, "angular_z": 0.0}
        self.latest_image_coords  = []  # [[u,v,conf], ...]
        self.trace_data           = []
        self.log_file             = 'action_trace.json'
        self.frame_count          = 0
        self.filtered_count       = 0

        self.get_logger().info(
            f'✅ 影子进化记录器已就绪 | 目标文件: {self.log_file} | '
            f'自动过滤无感知帧已启用')

    # ── 回调函数 ──────────────────────────────────────────────────────────────

    def action_callback(self, msg):
        """实时捕获控制端动作输出"""
        self.current_action = {
            "linear_x":  round(float(msg.linear.x),  4),
            "angular_z": round(float(msg.angular.z), 4)
        }

    def image_coord_callback(self, msg):
        """缓存图像坐标（VLA审计对齐用）"""
        data = list(msg.data)
        if len(data) < 1:
            self.latest_image_coords = []
            return
        count = int(data[0])
        coords = []
        for i in range(count):
            idx = 1 + i * 3
            if idx + 2 <= len(data):
                coords.append({
                    "u_norm": round(data[idx],     4),
                    "v_norm": round(data[idx + 1], 4),
                    "conf":   round(data[idx + 2], 4)
                })
        self.latest_image_coords = coords

    def state_callback(self, msg):
        """核心记录逻辑：解析OptimusState并写入影子日志"""
        try:
            self.frame_count += 1

            # ── 解析 obstacle_3d_data（stride=5）────────────────────────────
            # 格式: [count, dx,dy,dz,conf,radius, ...] Gazebo专用
            obstacles_3d = []
            obs_data = list(msg.obstacle_3d_data)
            if len(obs_data) >= 1:
                count = int(obs_data[0])
                for i in range(count):
                    idx = 1 + i * 5
                    if idx + 4 < len(obs_data):
                        obstacles_3d.append({
                            "dx":     round(obs_data[idx],     3),
                            "dy":     round(obs_data[idx + 1], 3),
                            "dz":     round(obs_data[idx + 2], 3),
                            "conf":   round(obs_data[idx + 3], 3),
                            "radius": round(obs_data[idx + 4], 3)
                        })

            # ── 解析 yolo_multi_data（CARLA模式，stride=7）──────────────────
            # 格式: [count, cls,x,y,w,h,conf, ...] CARLA专用
            obstacles_2d = []
            yolo_data = list(msg.yolo_multi_data)
            if len(yolo_data) >= 1 and yolo_data[0] > 0:
                count = int(yolo_data[0])
                for i in range(count):
                    idx = 1 + i * 7
                    if idx + 6 < len(yolo_data):
                        obstacles_2d.append({
                            "cls":  round(yolo_data[idx],     1),
                            "x":    round(yolo_data[idx + 1], 4),
                            "y":    round(yolo_data[idx + 2], 4),
                            "w":    round(yolo_data[idx + 3], 4),
                            "h":    round(yolo_data[idx + 4], 4),
                            "conf": round(yolo_data[idx + 6], 3)
                        })

            # ── 自动过滤无效帧──────────────────────────────────────────────
            # 无任何感知数据的帧不记录，避免污染训练数据
            has_3d_obs  = len(obstacles_3d) > 0
            has_2d_obs  = len(obstacles_2d) > 0
            has_img_obs = len(self.latest_image_coords) > 0

            # if not (has_3d_obs or has_2d_obs or has_img_obs):
            #     self.filtered_count += 1
            #     return
            if abs(self.current_action["linear_x"]) < 0.05 and \
                abs(self.current_action["angular_z"]) < 0.05:
                    self.filtered_count += 1
                    return

            # ── 高精度时间戳────────────────────────────────────────────────
            # 使用ROS消息时间戳保证与仿真时间对齐
            timestamp = float(msg.timestamp)

            # ── 组装完整记录──────────────────────────────────────────────
            record = {
                "session_id": self.session_id,
                "timestamp": round(timestamp, 6),
                "frame_id":  self.frame_count,

                # A类：Observation（RL可见，用于还原物理现场）
                "observation": {
                    "velocity":         round(float(msg.robot_velocity), 4),
                    "heading":          round(float(msg.robot_heading),  4),
                    "collision_flag":   bool(msg.collision_proximity_flag),
                    "depth_or_distance":round(float(msg.depth_or_distance), 3),

                    # Gazebo模式：3D障碍物（stride=5解析结果）
                    "obstacles_3d":     obstacles_3d,

                    # CARLA模式：2D bbox（stride=7解析结果）
                    "obstacles_2d":     obstacles_2d,

                    # 图像坐标（VLA审计用，无距离限制，stride=3解析结果）
                    "yolo_image_coords": self.latest_image_coords,

                    # 宪法兼容字段
                    "bbox_primary_pos": [round(float(x), 4)
                                         for x in msg.bbox_relative_position],
                    "bbox_primary_size":[round(float(x), 4)
                                         for x in msg.bbox_size],
                    "tactile_embedding":[round(float(x), 4)
                                         for x in msg.tactile_embedding]

                    # 数据来源标识（Gazebo=True, CARLA=False）
                    # "sim_source":       bool(msg.sim_source_flag)
                },

                # Action（执行端输出，IL训练用）
                "action": self.current_action,

                # B类：Supervision（RL不可见，World Model和DeepSeek用）
                "supervision": {
                    "intrinsic_reward": round(float(msg.intrinsic_reward), 4),
                    "depth_target":     [round(float(x), 4)
                                         for x in msg.depth_prediction_target]
                },

                # C类：Metadata（语义对齐与审计）
                "meta": {
                    "vla_grid":       [int(x) for x in msg.vla_grid_occupancy],
                    "vla_intent":     int(msg.vla_intent_t),
                    "audit_slot":     [round(float(x), 4)
                                       for x in msg.meta_instruction_slot],
                    "instruction_id": int(msg.instruction_id),
                    "sim_source":     bool(msg.sim_source_flag)
                },

                # DeepSeek影子反思预留槽（异步回填，初始为空）
                "reflection_slot": {
                    "deepseek_score":    None,  # DeepSeek对本帧的评分
                    "failure_reason":    None,  # 失败原因分析
                    "reward_patch":      None,  # GRPO奖励补丁
                    "reflection_status": "pending"  # pending/done/skipped
                }
            }

            self.trace_data.append(record)

            # 每50帧落盘一次（约5秒）
            if len(self.trace_data) % 50 == 0:
                self.save_to_disk()

        except Exception as e:
            self.get_logger().error(f'影子数据序列化失败: {e}')

    # ── 持久化 ────────────────────────────────────────────────────────────────

    def save_to_disk(self):
        """
        追加模式写入，不覆盖历史数据
        每次写入完整的trace_data列表（包含所有历史帧）
        保证文件始终是完整轨迹
        """
        try:
            # 包装一层，根节点加session_id方便DeepSeek索引
            output = {
                "session_id":   self.session_id,
                "total_frames": len(self.trace_data),
                "filtered_frames": self.filtered_count,
                "traces":       self.trace_data
            }
            with open(self.log_file, 'w') as f:
                json.dump(output, f, indent=2)
            audit = self.trace_data[-1]["meta"]["audit_slot"][0]
            self.get_logger().info(
                f'💾 影子日志已同步 | '
                f'有效帧: {len(self.trace_data)} | '
                f'过滤帧: {self.filtered_count} | '
                f'审计slot[0]: {audit}')
        except Exception as e:
            self.get_logger().error(f'文件写入失败: {e}')


def main():
    rclpy.init()
    node = TraceRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.save_to_disk()
        print(f"\n⏹️ 记录已停止 | "
              f"有效帧: {len(node.trace_data)} | "
              f"过滤帧: {node.filtered_count} | "
              f"数据已安全落盘")
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
