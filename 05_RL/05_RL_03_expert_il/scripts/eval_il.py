#!/usr/bin/env python3
"""
eval_il.py
==========
Phase5 Step4 验证：在 Gazebo 中评估 IL 模型效果

职责：
  加载 policy_il.pth，用神经网络替代 rule_based_expert 控制机器人，
  在 Gazebo 中跑指定数量的 episode，统计成功率和行为质量。

与 collect_expert.py 的区别：
  - 不写 h5 数据文件（评估不采集训练数据）
  - 不调用 rule_based_expert
  - 动作来源是 IL 神经网络
  - 只统计成功率和行为指标

运行方式（由 expert_master.py 调用，也可独立运行）：
  # 独立运行（节点已手动启动）
  python3 eval_il.py --episodes 10 --scene medium \
      --goal-x 12.0 --goal-y -2.0

  # 通过 expert_master.py 调用（推荐）
  python3 expert_master.py --scene medium --episodes 10 --eval-il

判定标准：
  成功率 > 70%：IL 模型合格，可作为 PPO 基座
  成功率 50-70%：可接受，PPO 会进一步改善
  成功率 < 50%：需要检查数据质量或重新训练

依赖节点（需提前启动）：
  与 collect_expert.py 相同，由 expert_master.py 负责启动

产出：
  data/il_weights/eval_il_report.json
"""

import argparse
import json
import os
import sys
import time
from collections import deque
from datetime import datetime

import numpy as np
import torch
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float32MultiArray

from optimus_interfaces.msg import OptimusState

sys.path.append(os.path.dirname(__file__))
from optimus_policy_net import OptimusPolicyNet, OBS_DIM, LINEAR_SCALE, ANGULAR_SCALE

import yaml
_CFG_PATH = os.path.join(os.path.dirname(__file__), 'config.yaml')
with open(_CFG_PATH) as f:
    CFG = yaml.safe_load(f)

COL = CFG['collection']

# 使用和 collect_expert.py 相同的判定参数
SUCCESS_DIST = COL['success_dist_normalized']
COLLISION_FRAMES = COL['collision_frames']
RESET_WAIT_SEC   = COL['reset_wait_sec']
CONTROL_HZ       = CFG['control']['hz']

OUTPUT_DIR   = os.path.join(os.path.dirname(__file__), '..', 'data')
WEIGHTS_DIR  = os.path.join(OUTPUT_DIR, 'il_weights')
MODEL_PATH   = os.path.join(WEIGHTS_DIR, 'policy_il.pth')


# ==============================================================================
# IL 模型控制器
# ==============================================================================

class ILController:
    """
    加载 IL 模型，输入 88 维 obs，输出物理速度动作。
    """
    def __init__(self, model_path: str, device: str = 'cpu'):
        self.device = torch.device(device)
        self.model  = OptimusPolicyNet().to(self.device)
        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device, weights_only=True))
        self.model.eval()
        print(f'✅ IL 模型已加载: {model_path}')

    def act(self, obs_np: np.ndarray) -> np.ndarray:
        """
        输入 88 维 obs（numpy），返回物理速度 [linear_x, angular_z]。
        OptimusPolicyNet.forward 已经乘了 scale，直接输出物理速度。
        """
        with torch.no_grad():
            obs_t  = torch.tensor(obs_np, dtype=torch.float32).unsqueeze(0).to(self.device)
            action = self.model(obs_t).squeeze(0).cpu().numpy()
        return action   # [linear_x m/s, angular_z rad/s]


# ==============================================================================
# 评估节点
# ==============================================================================

class ILEvalNode(Node):

    def __init__(self, args):
        super().__init__('il_eval')

        self.scene           = args.scene
        self.target_episodes = args.episodes
        self.max_steps       = args.max_steps
        self._goal_world     = (args.goal_x, args.goal_y)

        # IL 控制器
        self._il = ILController(MODEL_PATH)

        # 状态
        self._latest_state: OptimusState = None
        self._collecting   = False
        self._goal_sync_done = False

        # episode 统计
        self._ep_steps      = 0
        self._collision_buf = deque(maxlen=COLLISION_FRAMES)
        self._prev_action   = np.zeros(2, dtype=np.float32)
        self._prev_obs      = None

        # 评估统计
        self._reset_time = 0.0
        self._success_count = 0
        self._fail_count    = 0
        self._ep_index      = 0
        self._ep_records    = []   # 每个 episode 的详细记录

        # ROS2
        qos_be = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=5)

        self.create_subscription(
            OptimusState, '/optimus_state', self._state_cb, qos_be)
        self._cmd_pub  = self.create_publisher(Twist, '/cmd_vel', 10)
        self._goal_pub = self.create_publisher(
            Float32MultiArray, '/interface/xai_goal', 10)
        from std_msgs.msg import Bool as BoolMsg
        self._reset_odom_pub = self.create_publisher(
            BoolMsg, '/interface/reset_odom', 10)

        self.create_timer(1.0 / CONTROL_HZ, self._control_loop)

        self.get_logger().info(
            f'✅ ILEvalNode | scene={self.scene} | '
            f'episodes={self.target_episodes} | '
            f'goal=({args.goal_x:.2f},{args.goal_y:.2f})'
        )
        self.get_logger().info(
            f'SUCCESS_DIST={SUCCESS_DIST:.4f} (物理={SUCCESS_DIST*50:.1f}m)'
        )

    # ── 回调 ──────────────────────────────────────────────────────────────────

    def _state_cb(self, msg: OptimusState):
        self._latest_state = msg

    def _sync_goal(self):
        target_x, target_y = self._goal_world
        if self._latest_state is not None:
            curr = self._latest_state.current_goal
            if (len(curr) >= 2
                    and abs(float(curr[0]) - target_x) < 0.05
                    and abs(float(curr[1]) - target_y) < 0.05):
                self._goal_sync_done = True
                self.get_logger().info(
                    f'✅ goal 握手完成: ({float(curr[0]):.2f}, {float(curr[1]):.2f})')
                return
        pub_msg = Float32MultiArray()
        pub_msg.data = [float(target_x), float(target_y)]
        self._goal_pub.publish(pub_msg)

    def _build_obs(self, msg: OptimusState) -> np.ndarray:
        obs = np.zeros(88, dtype=np.float32)
        obs[0:64]  = msg.gnn_features
        obs[64:69] = msg.depth_sectors
        obs[69:72] = msg.goal_relative
        obs[72:75] = msg.robot_state
        obs[75:79] = msg.tactile_embedding[:4]
        obs[79:88] = msg.vla_intent
        return obs

    def _check_collision(self, msg: OptimusState) -> bool:
        hit = any(t > 0.5 for t in msg.tactile_embedding[:4])
        self._collision_buf.append(hit)
        return (len(self._collision_buf) == COLLISION_FRAMES
                and all(self._collision_buf))

    def _publish_cmd_physical(self, action_phys: np.ndarray):
        """直接发布物理速度（IL 模型输出已经是物理速度）。"""
        twist = Twist()
        twist.linear.x  = float(np.clip(action_phys[0], -LINEAR_SCALE, LINEAR_SCALE))
        twist.angular.z = float(np.clip(action_phys[1], -ANGULAR_SCALE, ANGULAR_SCALE))
        self._cmd_pub.publish(twist)

    def _stop_robot(self):
        self._cmd_pub.publish(Twist())

    # ── 主控循环 ───────────────────────────────────────────────────────────────

    def _control_loop(self):
        if not self._goal_sync_done:
            self._sync_goal()
            return

        if self._success_count + self._fail_count >= self.target_episodes:
            self._finish()
            return

        if self._latest_state is None:
            return

        msg = self._latest_state
        obs = self._build_obs(msg)

        if not self._collecting:
            if time.time() - self._reset_time < RESET_WAIT_SEC:
                return
            if float(obs[72]) > 0.05:
                return
            self._start_episode(obs)
            return

        # IL 模型推理
        action_phys = self._il.act(obs)
        self._publish_cmd_physical(action_phys)

        # 每20步打印一次
        if self._ep_steps % 20 == 0:
            dist_m = float(obs[69]) * 50.0
            self.get_logger().info(
                f'[ep={self._ep_index} step={self._ep_steps}] '
                f'dist={dist_m:.2f}m | '
                f'action=[{action_phys[0]:.2f}, {action_phys[1]:.2f}] | '
                f'depth_min={min(obs[64:69]):.2f}'
            )

        done_success   = float(obs[69]) < SUCCESS_DIST
        done_collision = self._check_collision(msg)
        done_timeout   = self._ep_steps >= self.max_steps
        done = done_success or done_collision or done_timeout

        self._prev_obs    = obs.copy()
        self._prev_action = action_phys.copy()
        self._ep_steps   += 1

        if done:
            self._end_episode(done_success, done_collision, done_timeout)

    # ── Episode 管理 ───────────────────────────────────────────────────────────

    def _start_episode(self, obs: np.ndarray):
        self._collecting  = True
        self._ep_steps    = 0
        self._prev_obs    = obs.copy()
        self._prev_action = np.zeros(2, dtype=np.float32)
        self._collision_buf.clear()
        dist_m = float(obs[69]) * 50.0
        self.get_logger().info(
            f'▶ Episode {self._ep_index} 开始 | '
            f'初始距离={dist_m:.2f}m')

    def _end_episode(self, success, collision, timeout):
        self._stop_robot()
        self._collecting = False
        reason = 'SUCCESS' if success else ('COLLISION' if collision else 'TIMEOUT')

        if success:
            self._success_count += 1
            self.get_logger().info(
                f'✅ {reason} | ep={self._ep_index} steps={self._ep_steps} | '
                f'成功={self._success_count}/{self.target_episodes}')
        else:
            self._fail_count += 1
            self.get_logger().warn(
                f'❌ {reason} | ep={self._ep_index} steps={self._ep_steps}')

        self._ep_records.append({
            'ep_index': self._ep_index,
            'result':   reason,
            'steps':    self._ep_steps,
        })

        self._ep_index += 1
        self._reset_robot()
        time.sleep(RESET_WAIT_SEC)

    def _reset_robot(self):
        import subprocess
        from std_msgs.msg import Bool as BoolMsg
        self._reset_time = time.time()
        cmd = (
            'ign service -s /world/diff_drive/set_pose '
            '--reqtype ignition.msgs.Pose '
            '--reptype ignition.msgs.Boolean '
            '--timeout 3000 '
            "--req 'name: \"vehicle_blue\" "
            'position: {x: 0, y: 0, z: 0.325} '
            "orientation: {w: 1, x: 0, y: 0, z: 0}'"
        )
        subprocess.run(cmd, shell=True, capture_output=True, text=True)
        reset_msg = BoolMsg()
        reset_msg.data = True
        self._reset_odom_pub.publish(reset_msg)
        time.sleep(1.5)

    # ── 收尾 ───────────────────────────────────────────────────────────────────

    def _finish(self):
        self._stop_robot()

        total        = self._success_count + self._fail_count
        success_rate = self._success_count / max(total, 1)
        avg_steps    = np.mean([r['steps'] for r in self._ep_records]) if self._ep_records else 0

        # 判定
        if success_rate >= 0.7:
            verdict = '✅ IL模型合格，可作为PPO基座'
        elif success_rate >= 0.5:
            verdict = '⚠️  可接受，PPO会进一步改善'
        else:
            verdict = '❌ 成功率偏低，建议检查数据质量或重新训练'

        self.get_logger().info(
            f'\n{"="*55}\n'
            f'IL 评估完成\n'
            f'  成功={self._success_count} 失败={self._fail_count}\n'
            f'  成功率={success_rate:.1%}\n'
            f'  平均步数={avg_steps:.0f}\n'
            f'  判定: {verdict}\n'
            f'{"="*55}'
        )

        report = {
            'timestamp':    datetime.now().isoformat(),
            'scene':        self.scene,
            'model_path':   MODEL_PATH,
            'episodes':     total,
            'success_count':self._success_count,
            'fail_count':   self._fail_count,
            'success_rate': round(success_rate, 3),
            'avg_steps':    round(float(avg_steps), 1),
            'verdict':      verdict,
            'ep_records':   self._ep_records,
            'params': {
                'success_dist_m': round(SUCCESS_DIST * 50, 2),
                'max_steps':      self.max_steps,
            },
        }

        report_path = os.path.join(WEIGHTS_DIR, 'eval_il_report.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        self.get_logger().info(f'📄 报告: {report_path}')

        raise SystemExit(0)


# ==============================================================================
# 主程序
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description='IL 模型 Gazebo 评估')
    parser.add_argument('--episodes',  type=int,   default=10)
    parser.add_argument('--scene',     type=str,   default='medium',
                        choices=['easy', 'medium'])
    parser.add_argument('--max-steps', type=int,   default=800,
                        dest='max_steps')
    parser.add_argument('--goal-x',   type=float, default=12.0,
                        dest='goal_x')
    parser.add_argument('--goal-y',   type=float, default=-2.0,
                        dest='goal_y')
    args = parser.parse_args()

    if not os.path.exists(MODEL_PATH):
        print(f'❌ 模型文件不存在: {MODEL_PATH}')
        print('请先运行 train_il.py 完成训练')
        sys.exit(1)

    rclpy.init()
    node = ILEvalNode(args)

    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        executor.shutdown()
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
