#!/usr/bin/env python3
"""
policy_inference_node.py
========================
Phase 6 核心：推理解耦节点

职责（唯一）：
  订阅 /optimus_state (88维)
  → PPO policy 推理
  → 发布 /cmd_vel

设计原则：
  - 完全不依赖 GazeboEnv / 训练框架
  - 完全不依赖 SB3 训练逻辑
  - 不做 reward / episode 管理
  - BCI接管：检测到 bci_active_flag 时直接透传BCI信号

使用方式：
  python3 policy_inference_node.py --model /path/to/policy_batch012_final.zip

依赖节点（需提前启动，与训练时相同）：
  - gz_yolo_perception_node_v2.py  → /perception/yolo_3d_obstacles
  - lidar_processor.py             → /perception/lidar_sectors
  - tactile_processor.py           → /perception/tactile_embedding
  - state_builder_v4.py            → /optimus_state
"""

import argparse
import os
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float32MultiArray

from optimus_interfaces.msg import OptimusState

# ==============================================================================
# 常量（与 gazebo_env.py 严格一致）
# ==============================================================================

OBS_DIM        = 88
MAX_LINEAR_VEL = 0.5   # m/s，与 OptimusBackbone LINEAR_SCALE 一致
MAX_ANGULAR_VEL = 1.0  # rad/s，与 OptimusBackbone ANGULAR_SCALE 一致
PUBLISH_HZ     = 10.0  # 推理频率（与 StateBuilder 一致）

# ==============================================================================
# 推理节点
# ==============================================================================

class PolicyInferenceNode(Node):

    def __init__(self, model_path: str):
        super().__init__('policy_inference_node')

        # ── 加载模型（只用 SB3 加载权重，不需要 env）────────────────────────
        self.get_logger().info(f'📂 加载模型: {model_path}')
        self._policy = self._load_policy(model_path)
        self.get_logger().info('✅ 模型加载完成')

        # ── 最新状态缓存 ──────────────────────────────────────────────────────
        self._latest_state: OptimusState = None

        # ── 统计 ──────────────────────────────────────────────────────────────
        self._infer_count   = 0
        self._bci_count     = 0
        self._no_state_warn = 0

        # ── QoS ──────────────────────────────────────────────────────────────
        qos_be = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5
        )

        # ── 订阅 /optimus_state ───────────────────────────────────────────────
        self.create_subscription(
            OptimusState,
            '/optimus_state',
            self._state_cb,
            qos_be
        )

        # ── 发布 /cmd_vel ─────────────────────────────────────────────────────
        self._cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        # ── 定时推理（10Hz）──────────────────────────────────────────────────
        self.create_timer(1.0 / PUBLISH_HZ, self._infer_and_publish)

        self.get_logger().info(
            f'✅ PolicyInferenceNode 已启动 | '
            f'obs={OBS_DIM}维 | {PUBLISH_HZ}Hz | '
            f'model={os.path.basename(model_path)}'
        )

    # ══════════════════════════════════════════════════════════════════════════
    # 模型加载（从 SB3 zip 中提取 policy，不需要 env）
    # ══════════════════════════════════════════════════════════════════════════

    def _load_policy(self, model_path: str):
        """
        从 SB3 的 .zip 加载 policy，不需要传入 env。
        只用 policy.predict()，完全不触发训练逻辑。
        """
        try:
            from stable_baselines3 import PPO
            import gymnasium as gym

            # 构造最小 dummy env，仅用于 PPO.load() 的接口要求
            # 加载完成后此 env 不再使用
            dummy_env = _DummyEnv(obs_dim=OBS_DIM)
            model = PPO.load(model_path, env=dummy_env, device='cpu')
            return model.policy
        except Exception as e:
            self.get_logger().error(f'模型加载失败: {e}')
            raise

    # ══════════════════════════════════════════════════════════════════════════
    # 回调
    # ══════════════════════════════════════════════════════════════════════════

    def _state_cb(self, msg: OptimusState):
        self._latest_state = msg

    # ══════════════════════════════════════════════════════════════════════════
    # 核心推理（10Hz）
    # ══════════════════════════════════════════════════════════════════════════

    def _infer_and_publish(self):
        state = self._latest_state

        # 无状态时发送停止指令，防止机器人失控
        if state is None:
            self._no_state_warn += 1
            if self._no_state_warn % 20 == 1:
                self.get_logger().warn('⚠️  等待 /optimus_state...')
            self._publish_twist(0.0, 0.0)
            return

        # ── BCI接管检测（Phase 6.3.1 冗余接管协议）────────────────────────
        if getattr(state, 'bci_active_flag', False):
            bci_sig = list(getattr(state, 'bci_override_signal', [0.0, 0.0]))
            linear_x  = float(np.clip(bci_sig[0], -1.0, 1.0) * MAX_LINEAR_VEL)
            angular_z = float(np.clip(bci_sig[1], -1.0, 1.0) * MAX_ANGULAR_VEL)
            self._publish_twist(linear_x, angular_z)
            self._bci_count += 1
            if self._bci_count % 20 == 1:
                self.get_logger().info(
                    f'🧠 BCI接管中 | linear={linear_x:.2f} angular={angular_z:.2f}')
            return

        # ── 构建88维obs（与 gazebo_env._build_obs 完全一致）─────────────────
        obs = self._build_obs(state)

        # ── PPO推理 ───────────────────────────────────────────────────────────
        try:
            obs_input = obs.reshape(1, -1)   # SB3要求 (1, 88)
            action, _ = self._policy.predict(obs_input, deterministic=True)
            action = action[0]               # (1, 2) → (2,)
        except Exception as e:
            self.get_logger().error(f'推理异常: {e}，发送停止指令')
            self._publish_twist(0.0, 0.0)
            return

        # PPO action_net 输出无内置scale（与IL的OptimusPolicyNet不同）
        # policy.predict() 输出在 action_space [-1, 1]，需乘以速度上限
        linear_x  = float(np.clip(action[0], -1.0, 1.0) * MAX_LINEAR_VEL)
        angular_z = float(np.clip(action[1], -1.0, 1.0) * MAX_ANGULAR_VEL)

        self._publish_twist(linear_x, angular_z)

        self._infer_count += 1
        if self._infer_count % 50 == 0:
            self.get_logger().info(
                f'[#{self._infer_count}] '
                f'linear={linear_x:.3f} angular={angular_z:.3f} | '
                f'goal_dist={float(obs[69]):.2f} | '
                f'sectors_min={float(obs[64:69].min()):.2f}'
            )
        # 推理后加这几行（调试用，确认后删除）
        if self._infer_count == 1:
            self.get_logger().info(
                f'[DEBUG] action原始输出: {action}'
                f' | linear_x(乘scale后)={linear_x:.3f}'
                f' | 理论最大={MAX_LINEAR_VEL}'
            )

    # ══════════════════════════════════════════════════════════════════════════
    # obs 构建（从 gazebo_env._build_obs 直接复制，保证一致性）
    # ══════════════════════════════════════════════════════════════════════════

    def _build_obs(self, msg: OptimusState) -> np.ndarray:
        """
        88维 obs 构建，严格对应 Phase1 数据宪法：
          [0:64]   gnn_features
          [64:69]  depth_sectors
          [69:72]  goal_relative
          [72:75]  robot_state
          [75:79]  tactile_embedding[:4]
          [79:88]  vla_intent（全零，已封存）
        """
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[0:64]  = np.array(msg.gnn_features,       dtype=np.float32)
        obs[64:69] = np.array(msg.depth_sectors,       dtype=np.float32)
        obs[69:72] = np.array(msg.goal_relative,       dtype=np.float32)
        obs[72:75] = np.array(msg.robot_state,         dtype=np.float32)
        obs[75:79] = np.array(msg.tactile_embedding,   dtype=np.float32)[:4]
        obs[79:88] = np.array(msg.vla_intent,          dtype=np.float32)  # 全零

        # NaN 保护
        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)
        return obs

    # ══════════════════════════════════════════════════════════════════════════
    # 发布 cmd_vel
    # ══════════════════════════════════════════════════════════════════════════

    def _publish_twist(self, linear_x: float, angular_z: float):
        twist = Twist()
        twist.linear.x  = linear_x
        twist.angular.z = angular_z
        self._cmd_pub.publish(twist)


# ==============================================================================
# DummyEnv（仅用于满足 PPO.load 接口，不实际运行）
# ==============================================================================

class _DummyEnv:
    """
    最小化 Gym 接口占位符。
    PPO.load() 需要 env 来确认 observation_space 和 action_space，
    但加载后不会实际调用 env 的任何方法。
    """
    def __init__(self, obs_dim: int = OBS_DIM):
        import gymnasium as gym
        self.observation_space = gym.spaces.Box(
            low=-2.0, high=2.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.num_envs = 1
        self.render_mode = None


# ==============================================================================
# 主程序
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Phase6 推理解耦节点 - 不依赖 GazeboEnv/训练框架')
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='PPO 模型路径，例如 ../models/stage6/policy_batch012_final.zip'
    )
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f'❌ 模型文件不存在: {args.model}')
        sys.exit(1)

    rclpy.init()
    node = PolicyInferenceNode(model_path=args.model)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('🛑 收到中断信号，停止机器人')
        # 确保停止
        node._publish_twist(0.0, 0.0)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
