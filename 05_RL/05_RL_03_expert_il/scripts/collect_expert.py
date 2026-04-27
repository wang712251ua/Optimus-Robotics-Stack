#!/usr/bin/env python3
"""
collect_expert.py
=================
专家数据采集主脚本（IL 阶段，Step 3）

修复记录 v2：
  1. numpy.int8 JSON序列化报错 → _json_convert 改用 np.integer/np.floating 基类
  2. goal_relative 归一化系数错误 → GOAL_NORM=50（来自 goal_manager.py）
     SUCCESS_DIST = 1.6/50 = 0.032（物理1.6m）
  3. forward reward 系数对应修正 × 50
  4. 轨迹图 dist 反算改为 × 50
  5. _make_trace 所有字段显式转为 Python 原生类型，彻底消除序列化问题
"""

import argparse
import json
import os
import time
from collections import deque
from datetime import datetime

import h5py
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float32MultiArray

from optimus_interfaces.msg import OptimusState
from rule_based_expert import RuleBasedExpert, normalized_to_physical
from std_msgs.msg import Bool # 确保开头有导入

class _CollectDone(Exception):
    pass

import yaml
_CFG_PATH = os.path.join(os.path.dirname(__file__), 'config.yaml')
with open(_CFG_PATH) as f:
    CFG = yaml.safe_load(f)

COL = CFG['collection']
REW = CFG['reward']
IMG = CFG['image_save']

# 修复1：GOAL_NORM=50（与 goal_manager.py 一致），物理1.6m → 1.6/50
GOAL_NORM        = 50.0

SUCCESS_DIST     = COL['success_dist_normalized']
COLLISION_FRAMES = COL['collision_frames']
RESET_WAIT_SEC   = COL['reset_wait_sec']
CONTROL_HZ       = CFG['control']['hz']

OUTPUT_DIR = os.path.join(os.path.dirname(__file__),
                          CFG['paths']['output_dir'])


# ==============================================================================
# JSON 序列化（修复2：用基类覆盖所有 numpy 子类型）
# ==============================================================================

def _json_convert(obj):
    if isinstance(obj, np.floating):   # float16/32/64 全覆盖
        return float(obj)
    if isinstance(obj, np.integer):    # int8/16/32/64/uint8... 全覆盖
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f'Not serializable: {type(obj)}')


# ==============================================================================
# Reward 计算
# ==============================================================================

def compute_reward(obs, next_obs, action, prev_action,
                   done_success, done_collision):
    dist_before = float(obs[69])
    dist_after  = float(next_obs[69])
    # 修复3：forward reward 乘以 GOAL_NORM 还原物理距离比例
    forward   = (dist_before - dist_after) * REW['forward_scale'] * GOAL_NORM
    collision = REW['collision_phase1'] if done_collision else 0.0
    smooth    = float(np.abs(action - prev_action).sum()) * REW['smooth_scale']
    time_p    = REW['time_penalty']
    success   = REW['success_bonus'] if done_success else 0.0
    return {
        'total':             float(forward + collision + smooth + time_p + success),
        'forward_progress':  float(forward),
        'collision_penalty': float(collision),
        'smooth_penalty':    float(smooth),
        'time_penalty':      float(time_p),
        'target_found':      float(success),
    }


# ==============================================================================
# 轨迹俯视图
# ==============================================================================

def save_trajectory_image(episode_idx, scene, obs_list,
                           goal_world, success, output_dir):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
    except ImportError:
        return

    img_dir = os.path.join(output_dir, IMG.get('output_subdir', 'images'))
    os.makedirs(img_dir, exist_ok=True)

    xs, ys = [], []
    for obs in obs_list:
        dist = obs[69] * GOAL_NORM      # 修复4：× 50
        xs.append(-dist * obs[71])      # cos(angle)
        ys.append(-dist * obs[70])      # sin(angle)

    fig, ax = plt.subplots(figsize=(8, 6))
    color = 'green' if success else 'red'
    ax.plot(xs, ys, color=color, linewidth=1.5, alpha=0.8, label='trajectory')
    ax.plot(xs[0],  ys[0],  'bo', markersize=8, label='start')
    ax.plot(xs[-1], ys[-1], 's',  color=color,  markersize=8, label='end')
    ax.plot(0, 0, 'r*', markersize=15, label='goal')
    ax.add_patch(patches.Circle((0, 0), radius=1.6, fill=False,
                                 linestyle='--', color='orange',
                                 label='success threshold 1.6m'))

    for i, obs in enumerate(obs_list):
        if any(obs[75:79] > 0.5):
            ax.plot(xs[i], ys[i], 'rx', markersize=6)

    gx, gy = goal_world
    ax.set_title(
        f'Episode {episode_idx} | scene={scene} | '
        f'{"SUCCESS" if success else "FAIL"}\n'
        f'goal=({gx:.1f},{gy:.1f})  steps={len(obs_list)}',
        fontsize=10,
    )
    ax.set_xlabel('X (relative to goal, m)')
    ax.set_ylabel('Y (relative to goal, m)')
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')

    fname = os.path.join(img_dir, f'ep_{episode_idx:04d}_{scene}.png')
    plt.tight_layout()
    plt.savefig(fname, dpi=100)
    plt.close(fig)


# ==============================================================================
# 数据采集节点
# ==============================================================================

class ExpertCollector(Node):

    def __init__(self, scene, target_episodes, max_steps,
                 goal_x, goal_y, save_images):
        super().__init__('expert_collector')

        self.scene           = scene
        self.target_episodes = target_episodes
        self.max_steps       = max_steps
        self.save_images     = save_images
        self._goal_world     = (goal_x, goal_y)

        self._latest_state: OptimusState = None
        self._expert = RuleBasedExpert()

        self._ep_obs      = []
        self._ep_actions  = []
        self._ep_rewards  = []
        self._ep_dones    = []
        self._ep_steps    = 0
        self._collision_buf = deque(maxlen=COLLISION_FRAMES)
        self._prev_action = np.zeros(2, dtype=np.float32)
        self._prev_obs    = None
        self._collecting  = False
        self._reset_time  = 0.0

        self._success_count = 0
        self._fail_count    = 0
        self._all_traces    = []
        self._ep_index      = 0

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        self._h5_path   = os.path.join(OUTPUT_DIR, f'expert_trajs_{scene}.h5')
        self._json_path = os.path.join(OUTPUT_DIR,
                                       f'action_trace_expert_{scene}.json')
        self._h5_file = h5py.File(self._h5_path, 'a')  # append模式

        qos_be = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=5)

        self.create_subscription(
            OptimusState, '/optimus_state', self._state_cb, qos_be)
        self._cmd_pub  = self.create_publisher(Twist, '/cmd_vel', 10)
        self._goal_pub = self.create_publisher(
            Float32MultiArray, '/interface/xai_goal', 10)

        self._goal_sync_done = False
        self._timer = self.create_timer(1.0 / CONTROL_HZ, self._control_loop)

        self.get_logger().info(
            f'✅ ExpertCollector | scene={scene} | '
            f'goal=({goal_x:.2f},{goal_y:.2f}) | '
            f'max_steps={max_steps} | 目标={target_episodes} ep'
        )
        self.get_logger().info(
            f'SUCCESS_DIST={SUCCESS_DIST:.4f} '
            f'(物理={SUCCESS_DIST * GOAL_NORM:.1f}m)'
        )
        self._reset_odom_pub = self.create_publisher(Bool, '/interface/reset_odom', 10)

    # ── 回调 ──────────────────────────────────────────────────────────────────

    def _state_cb(self, msg: OptimusState):
        self._latest_state = msg

    def _sync_goal(self):
        """
        握手同步：持续发布目标坐标，直到 state_builder 回传的
        current_goal 与预期一致才标记同步完成。
        每帧调用一次，直到 _goal_sync_done = True。
        """
        target_x, target_y = self._goal_world

        # 检查 state_builder 是否已经用上了新目标
        if self._latest_state is not None:
            curr = self._latest_state.current_goal
            if (len(curr) >= 2
                    and abs(float(curr[0]) - target_x) < 0.05
                    and abs(float(curr[1]) - target_y) < 0.05):
                self._goal_sync_done = True
                self.get_logger().info(
                    f'✅ goal 握手完成: state_builder 确认 '
                    f'({float(curr[0]):.2f}, {float(curr[1]):.2f})')
                return

        # 还没对上，继续发布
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

    def _publish_cmd(self, action_norm: np.ndarray):
        phys = normalized_to_physical(action_norm)
        twist = Twist()
        twist.linear.x  = float(phys[0])
        twist.angular.z = float(phys[1])
        self._cmd_pub.publish(twist)

    def _stop_robot(self):
        self._cmd_pub.publish(Twist())

    # ── 主控循环 ───────────────────────────────────────────────────────────────

    def _control_loop(self):
        if not self._goal_sync_done:
            self._sync_goal()
            return

        if (self._success_count >= self.target_episodes or
                self._fail_count >= 3):   # 失败3次放弃，换地图
            self._finish()
            return

        if self._latest_state is None:
            return

        msg = self._latest_state
        obs = self._build_obs(msg)

        if not self._collecting:
            # 守卫1：复位后等足够时间，让 set_pose 物理生效
            if time.time() - self._reset_time < RESET_WAIT_SEC:
                return
            # 守卫2：等车速归零
            if float(obs[72]) > 0.05:
                return
            self._start_episode(obs)
            return

        action_norm    = self._expert.act(obs)
        self._publish_cmd(action_norm)

        done_success   = float(obs[69]) < SUCCESS_DIST
        done_collision = self._check_collision(msg)
        done_timeout   = self._ep_steps >= self.max_steps
        done = done_success or done_collision or done_timeout

        # ── 调试打印（每20帧）────────────────────────────────────────────
        if self._ep_steps % 20 == 0 or done_success:
            dist_physical = float(obs[69]) * 50.0
            self.get_logger().info(
                f'[step={self._ep_steps}] '
                f'goal_rel[0]={obs[69]:.4f} (物理={dist_physical:.2f}m) '
                f'SUCCESS_DIST={SUCCESS_DIST:.4f} '
                f'done_success={done_success} | '
                f'depth={[round(float(v),2) for v in obs[64:69]]} | '
                f'action=[{action_norm[0]:.2f},{action_norm[1]:.2f}]'
            )

        reward_dict = compute_reward(
            obs=self._prev_obs, next_obs=obs,
            action=action_norm, prev_action=self._prev_action,
            done_success=done_success, done_collision=done_collision,
        )

        self._ep_obs.append(self._prev_obs.copy())
        self._ep_actions.append(action_norm.copy())
        self._ep_rewards.append(reward_dict['total'])
        self._ep_dones.append(done)
        self._all_traces.append(
            self._make_trace(msg, self._prev_obs, obs,
                             action_norm, reward_dict, done))

        self._prev_obs    = obs.copy()
        self._prev_action = action_norm.copy()
        self._ep_steps   += 1

        if done:
            self._end_episode(done_success, done_collision, done_timeout)

    # ── Episode 管理 ───────────────────────────────────────────────────────────

    def _start_episode(self, obs: np.ndarray):
        self._collecting  = True
        self._ep_obs      = []
        self._ep_actions  = []
        self._ep_rewards  = []
        self._ep_dones    = []
        self._ep_steps    = 0
        self._prev_obs    = obs.copy()
        self._prev_action = np.zeros(2, dtype=np.float32)
        self._collision_buf.clear()
        self._expert.reset()
        # 调试：打印 episode 开始时的初始状态
        dist_physical = float(obs[69]) * 50.0
        self.get_logger().info(
            f'▶ Episode {self._ep_index} 开始 | '
            f'成功={self._success_count} 失败={self._fail_count} | '
            f'初始goal_rel[0]={obs[69]:.4f} (物理={dist_physical:.2f}m) | '
            f'初始depth={[round(float(v),2) for v in obs[64:69]]}'
        )
        self.get_logger().info(
            f'🎯 goal世界坐标: {self._goal_world} | '
            f'current_goal from msg: {list(self._latest_state.current_goal)}'
        )

    def _end_episode(self, success, collision, timeout):
        self._stop_robot()
        self._collecting = False
        reason = ('SUCCESS' if success
                  else 'COLLISION' if collision else 'TIMEOUT')

        if success:
            self._success_count += 1
            self._save_episode()
            if self.save_images:
                save_trajectory_image(
                    episode_idx=self._ep_index,
                    scene=self.scene,
                    obs_list=self._ep_obs,
                    goal_world=self._goal_world,
                    success=True,
                    output_dir=OUTPUT_DIR,
                )
            self.get_logger().info(
                f'✅ {reason} | ep={self._ep_index} steps={self._ep_steps} | '
                f'成功={self._success_count}/{self.target_episodes}')
        else:
            self._fail_count += 1
            self.get_logger().warn(
                f'❌ {reason} | ep={self._ep_index} '
                f'steps={self._ep_steps} | 丢弃')

        self._ep_index += 1
        self._reset_robot()
        time.sleep(RESET_WAIT_SEC)

    def _reset_robot(self):
        import subprocess

        # 1. 物理复位
        cmd = (
            'ign service -s /world/diff_drive/set_pose '
            '--reqtype ignition.msgs.Pose '
            '--reptype ignition.msgs.Boolean '
            '--timeout 3000 '
            "--req 'name: \"vehicle_blue\" "
            'position: {x: 0, y: 0, z: 0.325} '
            "orientation: {w: 1, x: 0, y: 0, z: 0}'"
        )
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        if r.returncode == 0:
            self.get_logger().info('🚗 机器人已复位')
        else:
            self.get_logger().warn(f'⚠️ 复位失败: {r.stderr[:100]}')

        self._reset_time = time.time()

        # 2. 重置 odom（让 Gazebo 里程计从0重新开始）
        cmd_odom = (
            'ign service -s /world/diff_drive/reset_odom '
            '--reqtype ignition.msgs.Empty '
            '--reptype ignition.msgs.Boolean '
            '--timeout 1000 '
            "--req ''"
        )
        subprocess.run(cmd_odom, shell=True, capture_output=True, text=True)

        reset_msg = Bool()
        reset_msg.data = True
        self._reset_odom_pub.publish(reset_msg)
        self.get_logger().info('🔄 已发送里程计重置信号')

    # ── 数据保存 ───────────────────────────────────────────────────────────────

    def _save_episode(self):
        obs_arr      = np.array(self._ep_obs,     dtype=np.float32)
        action_arr   = np.array(self._ep_actions, dtype=np.float32)
        reward_arr   = np.array(self._ep_rewards, dtype=np.float32)
        done_arr     = np.array(self._ep_dones,   dtype=bool)
        next_obs_arr = np.concatenate([obs_arr[1:], obs_arr[-1:]], axis=0)

        # 用时间戳做唯一key，避免append模式冲突
        import time as _time
        grp = self._h5_file.create_group(
            f'episode_{int(_time.time()*1000)}')
        grp.create_dataset('obs',      data=obs_arr,      compression='gzip')
        grp.create_dataset('action',   data=action_arr,   compression='gzip')
        grp.create_dataset('next_obs', data=next_obs_arr, compression='gzip')
        grp.create_dataset('reward',   data=reward_arr,   compression='gzip')
        grp.create_dataset('done',     data=done_arr,     compression='gzip')
        grp.attrs['steps']  = self._ep_steps
        grp.attrs['scene']  = self.scene
        grp.attrs['goal_x'] = self._goal_world[0]
        grp.attrs['goal_y'] = self._goal_world[1]
        self._h5_file.flush()

    def _make_trace(self, msg, obs, next_obs, action, reward_dict, done):
        # 修复5：所有字段显式转为 Python 原生类型
        return {
            'session_id':       f'expert_{self.scene}_{self._ep_index:04d}',
            'frame_id':         int(self._ep_steps),
            'timestamp':        float(msg.timestamp),
            'observation':      [float(v) for v in obs],
            'action': {
                'linear_x':  float(action[0]),
                'angular_z': float(action[1]),
                'source':    'expert',
            },
            'next_observation': [float(v) for v in next_obs],
            'reward':           reward_dict,
            'done':             bool(done),
            'episode_step':     int(self._ep_steps),
            'goal': {
                'current_goal':           [float(v) for v in msg.current_goal],
                'goal_relative_distance': float(msg.goal_relative[0]),
                'goal_relative_angle':    float(msg.goal_relative[1]),
                'goal_updated':           bool(msg.goal_updated),
                'task_status':            str(msg.task_status),
            },
            'grpo_fields': {
                'episode_return': None, 'episode_length': None,
                'success':        None, 'collision_count': None,
                'path_efficiency':None, 'group_id':        None,
            },
            'xai_interface': {
                'deepseek_score': None,
                'preference_rank':None,
                'reward_patch':   None,
            },
            'bci_interface': {
                'override_active': bool(msg.bci_active_flag),
                'bci_signal':      [float(v) for v in msg.bci_override_signal],
                'uncertainty':     float(msg.bci_uncertainty),
            },
            'meta': {
                'vla_intent': [int(v) for v in msg.vla_intent],
                'sim_source': bool(msg.sim_source_flag),
                'episode_id': f'expert_{self.scene}_{self._ep_index:04d}',
                'scene':      self.scene,
            },
        }

    # ── 收尾 ───────────────────────────────────────────────────────────────────

    def _finish(self):
        self._timer.cancel()
        self._stop_robot()

        with open(self._json_path, 'w') as f:
            json.dump(self._all_traces, f, indent=2, default=_json_convert)

        self._h5_file.close()
        avg_steps, avg_smooth = self._compute_quality_metrics()

        total        = self._success_count + self._fail_count
        success_rate = self._success_count / max(total, 1)

        report = {
            'scene':          self.scene,
            'timestamp':      datetime.now().isoformat(),
            'success_count':  self._success_count,
            'fail_count':     self._fail_count,
            'success_rate':   round(success_rate, 3),
            'avg_steps':      round(avg_steps, 1),
            'avg_smoothness': round(avg_smooth, 4),
            'quality_pass': {
                'success_rate': success_rate > 0.8,
                'avg_steps':    avg_steps < 300,
                'smoothness':   avg_smooth < 0.1,
            },
            'success_dist_physical_m': round(SUCCESS_DIST * GOAL_NORM, 2),
            'h5_path':   self._h5_path,
            'json_path': self._json_path,
        }

        report_path = os.path.join(
            OUTPUT_DIR, f'collection_report_{self.scene}.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        self.get_logger().info(
            f'\n{"="*50}\n'
            f'采集完成！\n'
            f'  成功={self._success_count} 失败={self._fail_count}\n'
            f'  成功率={success_rate:.1%} '
            f'{"✅" if success_rate > 0.8 else "❌"}\n'
            f'  平均步数={avg_steps:.0f} '
            f'{"✅" if avg_steps < 300 else "⚠️ 偏多"}\n'
            f'  平滑度={avg_smooth:.4f} '
            f'{"✅" if avg_smooth < 0.1 else "⚠️ 偏抖"}\n'
            f'  报告={report_path}\n'
            f'{"="*50}'
        )
        raise _CollectDone()

    def _compute_quality_metrics(self):
        steps_list, smooth_list = [], []
        try:
            with h5py.File(self._h5_path, 'r') as f:
                for key in f.keys():
                    grp = f[key]
                    steps_list.append(int(grp.attrs['steps']))
                    actions = grp['action'][:]
                    if len(actions) > 1:
                        smooth_list.append(
                            float(np.abs(np.diff(actions, axis=0)).mean()))
        except Exception as e:
            self.get_logger().warn(f'质量指标计算失败: {e}')
        return (float(np.mean(steps_list))  if steps_list  else 0.0,
                float(np.mean(smooth_list)) if smooth_list else 0.0)


# ==============================================================================
# 主程序
# ==============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes',    type=int,   default=100)
    parser.add_argument('--scene',       type=str,   default='easy',
                        choices=['easy', 'medium'])
    parser.add_argument('--max-steps',   type=int,   default=400,
                        dest='max_steps')
    parser.add_argument('--goal-x',      type=float, default=16.0,
                        dest='goal_x')
    parser.add_argument('--goal-y',      type=float, default=0.0,
                        dest='goal_y')
    parser.add_argument('--save-images', action='store_true',
                        dest='save_images')
    args = parser.parse_args()

    rclpy.init()
    node = ExpertCollector(
        scene           = args.scene,
        target_episodes = args.episodes,
        max_steps       = args.max_steps,
        goal_x          = args.goal_x,
        goal_y          = args.goal_y,
        save_images     = args.save_images,
    )
    try:
        rclpy.spin(node)
    except _CollectDone:
        pass   # 正常完成，_finish()已经处理好了
    except KeyboardInterrupt:
        node.get_logger().info('用户中断，保存已有数据...')
        node._finish()
    finally:
        try:
            if rclpy.ok():
                node.destroy_node()
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
