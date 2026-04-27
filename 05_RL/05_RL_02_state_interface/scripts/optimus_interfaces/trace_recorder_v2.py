#!/usr/bin/env python3
"""
trace_recorder_v2.py
====================
职责：唯一的数据持久化出口

订阅：
  /optimus_state   (optimus_interfaces/OptimusState)
  /cmd_vel         (geometry_msgs/Twist)

输出：
  action_trace.json  供 graph_constructor_v2 训练和 DeepSeek 离线反思

设计原则：
  1. 严格对齐新版 OptimusState.msg（88维obs）
  2. 过滤条件：action接近零的帧不记录（车静止无意义）
  3. 每50帧落盘一次，Ctrl+C时强制落盘
  4. A/B/C三类字段分开存储，graph_constructor只读observation
  5. reflection_slot预留给DeepSeek离线回填
"""

import rclpy
from rclpy.node import Node
from optimus_interfaces.msg import OptimusState
from geometry_msgs.msg import Twist
import json
from datetime import datetime


# 过滤阈值：action绝对值低于此值视为静止，不记录
ACTION_FILTER_THRESHOLD = 0.05
# 落盘频率（帧数）
SAVE_EVERY_N_FRAMES = 50


class TraceRecorderV2(Node):

    def __init__(self):
        super().__init__('trace_recorder_v2')

        self.session_id   = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.log_file     = 'action_trace.json'
        self.trace_data   = []
        self.frame_count  = 0
        self.filtered_count = 0

        # 当前action缓存（来自/cmd_vel）
        self._action = {"linear_x": 0.0, "angular_z": 0.0}

        # 订阅
        self.create_subscription(
            OptimusState, '/optimus_state', self._state_cb, 10)
        self.create_subscription(
            Twist, '/cmd_vel', self._action_cb, 10)

        self.get_logger().info(
            f'✅ TraceRecorderV2已启动 | '
            f'session={self.session_id} | '
            f'输出={self.log_file}'
        )

    # ── 回调 ──────────────────────────────────────────────────────────────────

    def _action_cb(self, msg: Twist):
        self._action = {
            "linear_x":  round(float(msg.linear.x),  4),
            "angular_z": round(float(msg.angular.z), 4)
        }

    def _state_cb(self, msg: OptimusState):
        try:
            self.frame_count += 1

            # ── 过滤静止帧 ────────────────────────────────────────────────────
            if (abs(self._action["linear_x"])  < ACTION_FILTER_THRESHOLD and
                abs(self._action["angular_z"]) < ACTION_FILTER_THRESHOLD):
                self.filtered_count += 1
                return

            # ══════════════════════════════════════════════════════════════════
            # A类：Observation（RL可见，graph_constructor训练用）
            # 严格对齐88维obs结构
            # ══════════════════════════════════════════════════════════════════
            observation = {
                # [0:64] GNN特征
                "gnn_features":   [round(float(x), 4)
                                   for x in msg.gnn_features],

                # [64:69] 激光雷达5扇区
                "depth_sectors":  [round(float(x), 4)
                                   for x in msg.depth_sectors],

                # [69:72] 目标相对向量[dist/50, sin, cos]
                "goal_relative":  [round(float(x), 4)
                                   for x in msg.goal_relative],

                # [72:75] 运动状态[linear_v, heading, angular_v]
                "robot_state":    [round(float(x), 4)
                                   for x in msg.robot_state],

                # [75:79] 触觉前4位（PPO只用前4位）
                "tactile_active": [round(float(x), 4)
                                   for x in msg.tactile_embedding[:4]],

                # [79:88] VLA九宫格
                "vla_intent":     [int(x) for x in msg.vla_intent],

                # 完整触觉16维（日志保留，graph_constructor不用）
                "tactile_full":   [round(float(x), 4)
                                   for x in msg.tactile_embedding],

                # 原始障碍物数据（graph_constructor_v2用于构建图）
                # 格式：[{dx,dy,dz,conf,radius}, ...]
                "obstacles_3d":   self._parse_obstacles(
                                      list(msg.yolo_raw_detections)),

                # 里程计速度（graph_constructor_v2的_build_node_features用）
                "velocity":       round(float(msg.robot_state[0]), 4),
            }

            # ══════════════════════════════════════════════════════════════════
            # B类：Supervision（RL不可见，World Model和DeepSeek用）
            # ══════════════════════════════════════════════════════════════════
            supervision = {
                # World Model训练标签（当前帧sectors，下帧更新时作为上帧target）
                "depth_prediction_target": [round(float(x), 4)
                                            for x in msg.depth_prediction_target],
                # DeepSeek离线回填，实时运行时为0
                "intrinsic_reward": round(float(msg.intrinsic_reward), 4),
            }

            # ══════════════════════════════════════════════════════════════════
            # C类：Metadata（语义/协议/接口，不进训练）
            # ══════════════════════════════════════════════════════════════════
            meta = {
                "sim_source":          bool(msg.sim_source_flag),
                "instruction_id":      int(msg.instruction_id),
                "xai_target_class":    str(msg.xai_target_class),
                "xai_search_direction":int(msg.xai_search_direction),
                "task_status":         str(msg.task_status),
                "current_goal":        [round(float(x), 4)
                                        for x in msg.current_goal],
                "goal_updated":        bool(msg.goal_updated),
                "bci_active_flag":     bool(msg.bci_active_flag),
                # DeepSeek修正插槽（只记录[0]用于审计，全128维太大）
                "audit_slot_0":        round(float(
                                           msg.meta_instruction_slot[0]
                                           if len(msg.meta_instruction_slot) > 0
                                           else 0.0), 4),
            }

            # ── 组装完整记录 ──────────────────────────────────────────────────
            record = {
                "session_id": self.session_id,
                "frame_id":   self.frame_count,
                "timestamp":  round(float(msg.timestamp), 6),

                "observation": observation,
                "action":      self._action.copy(),
                "supervision": supervision,
                "meta":        meta,

                # DeepSeek影子反思预留槽（异步回填，初始为空）
                "reflection_slot": {
                    "deepseek_score":    None,
                    "failure_reason":    None,
                    "reward_patch":      None,
                    "reflection_status": "pending"
                }
            }

            self.trace_data.append(record)

            # 每50帧落盘
            if len(self.trace_data) % SAVE_EVERY_N_FRAMES == 0:
                self._save()

        except Exception as e:
            self.get_logger().error(f'记录失败: {e}')

    # ── 工具 ──────────────────────────────────────────────────────────────────

    def _parse_obstacles(self, raw: list) -> list:
        """
        解析yolo_raw_detections的stride=5格式：
        [count, dx,dy,dz,conf,radius, ...]
        返回：[{dx,dy,dz,conf,radius}, ...]
        graph_constructor_v2的_build_node_features需要此格式
        """
        if len(raw) < 1:
            return []
        count     = int(raw[0])
        obstacles = []
        for i in range(min(count, 5)):
            idx = 1 + i * 5
            if idx + 4 < len(raw):
                obstacles.append({
                    "dx":     round(raw[idx],     3),
                    "dy":     round(raw[idx + 1], 3),
                    "dz":     round(raw[idx + 2], 3),
                    "conf":   round(raw[idx + 3], 3),
                    "radius": round(raw[idx + 4], 3),
                })
        return obstacles

    def _save(self):
        """落盘：完整覆盖写入（保证文件始终完整）"""
        try:
            output = {
                "session_id":      self.session_id,
                "total_frames":    len(self.trace_data),
                "filtered_frames": self.filtered_count,
                "traces":          self.trace_data
            }
            with open(self.log_file, 'w') as f:
                json.dump(output, f, indent=2)

            self.get_logger().info(
                f'💾 落盘 | 有效帧:{len(self.trace_data)} | '
                f'过滤帧:{self.filtered_count}'
            )
        except Exception as e:
            self.get_logger().error(f'落盘失败: {e}')


def main():
    rclpy.init()
    node = TraceRecorderV2()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node._save()
        print(f'\n⏹️  已停止 | '
              f'有效帧:{len(node.trace_data)} | '
              f'过滤帧:{node.filtered_count} | '
              f'数据已落盘')
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
