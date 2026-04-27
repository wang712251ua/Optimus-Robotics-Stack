#!/usr/bin/env python3
"""
gazebo_env.py  （v2）
=====================
Gym接口，连接Gazebo和PPO训练。

修改记录（v2）：
  1. reset()支持seed参数 → scene_id = "level{N}_seed{S}"
  2. action_trace写h5（逐帧）+ json摘要（episode结束回填）
  3. episode_return / success / collision 在episode结束时回填
  4. VLA封存：obs[79:88]全零（state_builder已处理）
  5. SUCCESS_DIST=0.032（物理1.6m）

依赖（需提前启动，由rl_master.py负责）：
  - Gazebo + ros_gz_bridge
  - lidar_processor, tactile_processor
  - state_builder_v4（vla_intent全零）
  - rl_scene.py（地图生成）
"""

import json
import os
import subprocess
import time
from collections import deque

import gymnasium as gym
import h5py
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, Float32MultiArray

from optimus_interfaces.msg import OptimusState

# ==============================================================================
# 常量
# ==============================================================================

OBS_DIM          = 88
ACTION_DIM       = 2
SUCCESS_DIST     = 0.05
COLLISION_FRAMES = 3
GOAL_NORM        = 50.0
RESET_WAIT       = 2.5
GOAL_SYNC_TIMEOUT = 10.0
MAX_LINEAR_VEL   = 0.5
MAX_ANGULAR_VEL  = 1.0

# MAX_STEPS = {1: 800, 2: 1200, 3: 1500}
MAX_STEPS = {0: 600, 1: 1200, 11: 800, 2: 1200, 3: 1500, 99: 2000}

# REWARD_FORWARD_SCALE     =  2.5
# REWARD_SUCCESS_BONUS     = 10.0
# REWARD_TIME_PENALTY      = -0.01
# REWARD_SMOOTH_SCALE      = -0.1
# COLLISION_PENALTY_PHASE1 = -5.0
# COLLISION_PENALTY_PHASE2 = -20.0
REWARD_FORWARD_SCALE     = 5.0    # 从2.5增大到4.0，让前进信号更强
REWARD_SUCCESS_BONUS     = 15.0   # 从10增大到15，成功奖励更诱人
REWARD_TIME_PENALTY      = -0.05 # 从-0.01减小，给车更多时间探索
REWARD_SMOOTH_SCALE      = -0.05  # 从-0.1减小，走廊需要更多转向
COLLISION_PENALTY_PHASE1 = -3.0   # 从-5减小，降低探索代价
COLLISION_PENALTY_PHASE2 = -10.0  # 从-20减小，走廊场景不宜过重

DATA_DIR     = os.path.join(os.path.dirname(__file__), '../data')
# H5_PATH      = os.path.join(DATA_DIR, 'ppo_trace.h5')
# SUMMARY_PATH = os.path.join(DATA_DIR, 'ppo_trace_summary.json')
STAGE        = os.environ.get('TRAIN_STAGE', 'stage1')
H5_PATH      = os.path.join(DATA_DIR, STAGE, 'ppo_trace.h5')
SUMMARY_PATH = os.path.join(DATA_DIR, STAGE, 'ppo_trace_summary.json')

# ==============================================================================
# ROS2节点
# ==============================================================================

class _EnvNode(Node):

    def __init__(self):
        super().__init__('gazebo_env_node')
        qos_be = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=5)

        self._latest_state = None
        self.create_subscription(
            OptimusState, '/optimus_state', self._state_cb, qos_be)
        from nav_msgs.msg import Odometry
        self._robot_y        = 0.0
        self._robot_x = 0.0
        self._robot_y_offset = 0.0
        self.create_subscription(
            Odometry, '/model/vehicle_blue/odometry', self._odom_cb, qos_be)
        self._cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self._goal_pub = self.create_publisher(
            Float32MultiArray, '/interface/xai_goal', 10)
        self._reset_odom_pub = self.create_publisher(
            Bool, '/interface/reset_odom', 10)

    def _state_cb(self, msg):
        self._latest_state = msg

    def spin_once(self):
        rclpy.spin_once(self, timeout_sec=0.05)

    def publish_cmd(self, action_norm):
        twist = Twist()
        twist.linear.x  = float(np.clip(action_norm[0], -1, 1) * MAX_LINEAR_VEL)
        twist.angular.z = float(np.clip(action_norm[1], -1, 1) * MAX_ANGULAR_VEL)
        self._cmd_pub.publish(twist)

    def stop_robot(self):
        self._cmd_pub.publish(Twist())

    def publish_goal(self, gx, gy):
        msg = Float32MultiArray()
        msg.data = [float(gx), float(gy)]
        self._goal_pub.publish(msg)

    def publish_reset_odom(self):
        msg = Bool()
        msg.data = True
        self._reset_odom_pub.publish(msg)

    def get_state(self):
        return self._latest_state
    
    def _odom_cb(self, msg):
        self._robot_x = msg.pose.pose.position.x
        self._robot_y = msg.pose.pose.position.y

    def get_robot_y(self):
        return self._robot_y - self._robot_y_offset

    def reset_y_offset(self):
        self._robot_y_offset = self._robot_y

# ==============================================================================
# GazeboEnv
# ==============================================================================

class GazeboEnv(gym.Env):
    """
    参数：
      level           : 课程难度（1/2/3）
      collision_phase : 1=探索期不done，2=稳固期done
    """

    metadata = {'render_modes': []}

    # def __init__(self, level: int = 1, collision_phase: int = 1):
    def __init__(self, level: int = 1, collision_phase: int = 1, data_dir=None,
             corridor_group_order='ABC', corridor_goal_pos='mid'):
        super().__init__()

        self.level           = level
        self.collision_phase = collision_phase
        self.max_steps       = MAX_STEPS[level]

        self.observation_space = gym.spaces.Box(
            low=-2.0, high=2.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32)

        if not rclpy.ok():
            rclpy.init()
        self._node = _EnvNode()

        self._step_count         = 0
        self._prev_obs           = None
        self._prev_action        = np.zeros(ACTION_DIM, dtype=np.float32)
        self._collision_buf      = deque(maxlen=COLLISION_FRAMES)
        self._goal_x             = 0.0
        self._goal_y             = 0.0
        self._scene_id           = 'init'
        self._current_seed       = 0
        self._next_seed = None
        self._corridor_group_order = corridor_group_order
        self._corridor_goal_pos    = corridor_goal_pos
        self._corridor_y_min       = -7.0
        self._corridor_y_max       =  7.0
        self._ep_steps_buf       = []
        self._episode_return_sum = 0.0
        

        self.episode_count   = 0
        self.success_count   = 0
        self.collision_count = 0

        # os.makedirs(DATA_DIR, exist_ok=True)
        # os.makedirs(os.path.join(DATA_DIR, STAGE), exist_ok=True)
        # self._h5_file      = h5py.File(H5_PATH, 'a')
        # self._summary_list  = self._load_existing_summary()
        # self._ep_key_offset = len(self._h5_file.keys())  # 已有key数量作为offset
        _data_dir = data_dir if data_dir else os.path.join(DATA_DIR, STAGE)
        os.makedirs(_data_dir, exist_ok=True)
        self._h5_path      = os.path.join(_data_dir, 'ppo_trace.h5')
        self._summary_path = os.path.join(_data_dir, 'ppo_trace_summary.json')
        self._h5_file      = h5py.File(self._h5_path, 'a')
        self._summary_list  = self._load_existing_summary()
        self._ep_key_offset = len(self._h5_file.keys())

    # ══════════════════════════════════════════════════════════════════════════
    # Gym接口
    # ══════════════════════════════════════════════════════════════════════════

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if hasattr(self, '_next_seed') and self._next_seed is not None:
            self._current_seed = self._next_seed
            self._next_seed = None
        elif seed is not None:
            self._current_seed = seed
        self._scene_id = f'level{self.level}_seed{self._current_seed}'

        self._goal_x, self._goal_y = self._generate_scene(self._current_seed)
        self._reset_robot_pose()
        time.sleep(RESET_WAIT)
        self._node.publish_reset_odom()
        self._wait_robot_stop()

        prev_y = None
        for _ in range(20):
            self._node.spin_once()
            time.sleep(0.05)
            curr_y = self._node._robot_y
            if prev_y is not None and abs(curr_y - prev_y) < 1e-3:
                break
            prev_y = curr_y

        self._node.reset_y_offset()
        self._sync_goal()

        obs = self._get_obs()

        self._step_count         = 0
        self._prev_obs           = obs.copy()
        self._prev_action        = np.zeros(ACTION_DIM, dtype=np.float32)
        self._collision_buf.clear()
        self._ep_steps_buf       = []
        self._episode_return_sum = 0.0
        self.episode_count      += 1

        info = {'goal_x': self._goal_x, 'goal_y': self._goal_y,
                'level': self.level, 'scene_id': self._scene_id}
        return obs, info

    def step(self, action: np.ndarray):
        self._node.publish_cmd(action)
        self._node.spin_once()

        obs            = self._get_obs()
        done_success   = float(obs[69]) < SUCCESS_DIST
        done_collision = self._check_collision()
        done_timeout   = self._step_count >= self.max_steps

        if done_collision and self.collision_phase == 2:
            terminated = True
        else:
            terminated = done_success

        truncated = done_timeout and not terminated

        reward, reward_info = self._compute_reward(
            obs, action, done_success, done_collision)

        self._episode_return_sum += reward

        self._ep_steps_buf.append({
            'obs':     self._prev_obs.copy(),
            'action':  action.copy(),
            'reward':  float(reward),
            'done':    bool(terminated or truncated),
            'world_x': float(self._node._robot_x),
            'world_y': float(self._node._robot_y),
        })

        self._prev_obs    = obs.copy()
        self._prev_action = action.copy()
        self._step_count += 1

        if done_success:
            self.success_count += 1
        if done_collision:
            self.collision_count += 1

        if terminated or truncated:
            self._node.stop_robot()
            self._flush_episode(done_success, done_collision)

        info = {
            'reward_forward':   reward_info['forward'],
            'reward_collision': reward_info['collision'],
            'reward_smooth':    reward_info['smooth'],
            'reward_success':   reward_info['success'],
            'done_success':     done_success,
            'done_collision':   done_collision,
            'done_timeout':     done_timeout,
            'step':             self._step_count,
            'level':            self.level,
            'scene_id':         self._scene_id,
            'episode_return':   self._episode_return_sum,
        }
        if self._step_count % 100 == 0:
            print(f'  step={self._step_count} '
                f'dist={float(obs[69])*50:.1f}m '
                f'linear_v={float(obs[72])*0.5:.2f}m/s')
        return obs, reward, terminated, truncated, info

    def close(self):
        self._node.stop_robot()
        self._node.destroy_node()
        self._h5_file.close()
        self._save_summary()

    # ══════════════════════════════════════════════════════════════════════════
    # 数据记录
    # ══════════════════════════════════════════════════════════════════════════

    def _flush_episode(self, success: bool, collision: bool):
        if not self._ep_steps_buf:
            return

        ep_key = f'ep_{self._ep_key_offset + self.episode_count:06d}'
        grp      = self._h5_file.create_group(ep_key)
        obs_arr  = np.array([s['obs']    for s in self._ep_steps_buf],
                             dtype=np.float32)
        act_arr  = np.array([s['action'] for s in self._ep_steps_buf],
                             dtype=np.float32)
        rew_arr  = np.array([s['reward'] for s in self._ep_steps_buf],
                             dtype=np.float32)
        done_arr = np.array([s['done']   for s in self._ep_steps_buf],
                             dtype=bool)
        # 正常帧：next_obs = 下一帧obs
        # 终止帧：next_obs = 全零（terminal state，不应bootstrap）
        terminal_obs = np.zeros_like(obs_arr[-1:])
        next_obs = np.concatenate([obs_arr[1:], terminal_obs], axis=0)

        grp.create_dataset('obs',      data=obs_arr,  compression='gzip')
        grp.create_dataset('action',   data=act_arr,  compression='gzip')
        grp.create_dataset('next_obs', data=next_obs, compression='gzip')
        grp.create_dataset('reward',   data=rew_arr,  compression='gzip')
        grp.create_dataset('done',     data=done_arr, compression='gzip')

        grp.attrs['scene_id']       = self._scene_id
        grp.attrs['level']          = self.level
        grp.attrs['episode_return'] = float(self._episode_return_sum)
        grp.attrs['episode_length'] = self._step_count
        grp.attrs['success']        = bool(success)
        grp.attrs['collision']      = bool(collision)
        grp.attrs['goal_x']         = float(self._goal_x)
        grp.attrs['goal_y']         = float(self._goal_y)
        grp.attrs['terminal'] = 'success' if success else 'collision' if collision else 'timeout'
        self._h5_file.flush()

        self._summary_list.append({
            'ep_key':         ep_key,
            'scene_id':       self._scene_id,
            'level':          self.level,
            'episode_return': float(self._episode_return_sum),
            'episode_length': self._step_count,
            'success':        bool(success),
            'collision':      bool(collision),
        })

        if self.episode_count % 10 == 0:
            self._save_summary()

        self._save_trajectory_image(success, collision)
        self._ep_steps_buf = []

    def _save_trajectory_image(self, success: bool, collision: bool):
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import matplotlib.patches as patches
            import shutil
            import json as _json
        except ImportError:
            return

        if not self._ep_steps_buf:
            return

        # ==================== 关键修复（只改这里） ====================
        # 为当前 episode 复制一份独立的 layout 文件，避免被下一个 reset 覆盖
        original_layout = "/tmp/rl_layout.json"
        episode_layout = f"/tmp/rl_layout_ep_{self.episode_count:06d}.json"
        
        try:
            if os.path.exists(original_layout):
                shutil.copy2(original_layout, episode_layout)
                with open(episode_layout) as f:
                    layout = _json.load(f)
            else:
                layout = {}
        except Exception:
            layout = {}
        # ============================================================

        obs_list = [s['obs'] for s in self._ep_steps_buf]
        if len(obs_list) < 2:
            return

        # 统一使用 world 坐标（不做相对转换）
        xs = [s['world_x'] for s in self._ep_steps_buf]
        ys = [s['world_y'] for s in self._ep_steps_buf]

        gx = self._goal_x
        gy = self._goal_y

        result = 'SUCCESS' if success else ('COLLISION' if collision else 'TIMEOUT')
        color  = 'green' if success else 'red'

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(xs, ys, color=color, linewidth=1.5, alpha=0.8, label='trajectory')
        ax.plot(xs[0], ys[0], 'bo', markersize=8, label='start')
        ax.plot(xs[-1], ys[-1], 's', color=color, markersize=8, label='end')
        ax.plot(gx, gy, 'r*', markersize=15, label='goal')
        ax.add_patch(patches.Circle(
            (gx, gy), radius=SUCCESS_DIST * GOAL_NORM,
            fill=False, linestyle='--', color='orange',
            label=f'success={SUCCESS_DIST*GOAL_NORM:.1f}m'))

        # 碰撞点标记（红X）
        for i, obs in enumerate(obs_list):
            if any(obs[75:79] > 0.5):
                ax.plot(xs[i], ys[i], 'rx', markersize=6)

        # 使用当前 episode 专属的 layout 绘制障碍物（不再读全局文件）
        try:
            for obs in layout.get('obstacles', []):
                ox  = obs['x']
                oy  = obs['y']
                yaw = obs.get('yaw', 0.0)
                if abs(yaw) < 0.1:   # 纵向停放
                    w, h = 4.0, 2.0
                else:                 # 横向停放（yaw=90）
                    w, h = 2.0, 4.0
                rect = patches.Rectangle(
                    (ox - w/2, oy - h/2), w, h,
                    linewidth=1.5, edgecolor='gray',
                    facecolor='lightgray', alpha=0.6,
                )
                ax.add_patch(rect)
        except Exception:
            pass

        ax.set_title(
            f'ep={self.episode_count:04d} | {result} | '
            f'steps={self._step_count}\n'
            f'goal=({self._goal_x:.1f},{self._goal_y:.1f}) '
            f'scene={self._scene_id}',
            fontsize=9,
        )
        ax.set_xlabel('World X (m)')
        ax.set_ylabel('World Y (m)')
        ax.legend(fontsize=7, loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

        img_dir = os.path.join(os.path.dirname(self._h5_path), 'trajectories')
        os.makedirs(img_dir, exist_ok=True)
        fname = os.path.join(
            img_dir,
            f'ep_{self.episode_count:04d}_{result}.png'
        )
        plt.tight_layout()
        plt.savefig(fname, dpi=100)
        plt.close(fig)

        # 清理临时 layout 文件（可选，不影响任何逻辑）
        try:
            if os.path.exists(episode_layout):
                os.remove(episode_layout)
        except Exception:
            pass

    def _save_summary(self):
        with open(self._summary_path, 'w') as f:
        # with open(SUMMARY_PATH, 'w') as f:
            json.dump(self._summary_list, f, indent=2)

    def _load_existing_summary(self):
        if os.path.exists(self._summary_path):
            try:
                with open(self._summary_path) as f:
                    return json.load(f)
            except Exception:
                pass
        return []

    # ══════════════════════════════════════════════════════════════════════════
    # 内部方法
    # ══════════════════════════════════════════════════════════════════════════

    def _get_obs(self) -> np.ndarray:
        for _ in range(50):
            self._node.spin_once()
            state = self._node.get_state()
            if state is not None:
                return self._build_obs(state)
            time.sleep(0.1)
        print('⚠️  get_obs超时，返回全零')
        return np.zeros(OBS_DIM, dtype=np.float32)

    def _build_obs(self, msg) -> np.ndarray:
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[0:64]  = msg.gnn_features
        obs[64:69] = msg.depth_sectors
        obs[69:72] = msg.goal_relative
        obs[72:75] = msg.robot_state
        obs[75:79] = msg.tactile_embedding[:4]
        obs[79:88] = msg.vla_intent
        assert not np.any(np.isnan(obs)), 'obs含NaN'
        return obs

    def _check_collision(self) -> bool:
        state = self._node.get_state()
        if state is None:
            return False
        hit = any(t > 0.5 for t in state.tactile_embedding[:4])
        self._collision_buf.append(hit)
        return (len(self._collision_buf) == COLLISION_FRAMES
                and all(self._collision_buf))

    def _compute_reward(self, obs, action, done_success, done_collision):
        if self._prev_obs is not None:
            forward = ((float(self._prev_obs[69]) - float(obs[69]))
                       * REWARD_FORWARD_SCALE * GOAL_NORM)
        else:
            forward = 0.0

        if done_collision:
            collision = (COLLISION_PENALTY_PHASE2
                         if self.collision_phase == 2
                         else COLLISION_PENALTY_PHASE1)
        else:
            collision = 0.0

        smooth  = float(np.abs(action - self._prev_action).sum()) * REWARD_SMOOTH_SCALE
        time_p  = REWARD_TIME_PENALTY
        success = REWARD_SUCCESS_BONUS if done_success else 0.0

        # wall_penalty = 0.0
        # if self.level == 99:
        #     robot_y = self._node.get_robot_y()
        #     if abs(robot_y) > 6.5:
        #         wall_penalty = -50.0
        #     elif abs(robot_y) > 5.5:
        #         wall_penalty = -10.0 * (abs(robot_y) - 5.5)

        # total = forward + collision + smooth + time_p + success + wall_penalty
        # 靠近目标额外奖励：dist<0.3(15m)时开始，越近越大
        dist = float(obs[69])
        proximity = max(0.0, (0.15 - dist) * 10.0) if dist < 0.15 else 0.0
        total = forward + collision + smooth + time_p + success + proximity

        return total, {'forward': forward, 'collision': collision,
                       'smooth': smooth,   'success': success}

    def _generate_scene(self, seed):
        if self.level == 99:
            # 走廊模式：调用rl_scene_corridor.py
            script = os.path.join(os.path.dirname(__file__), 'rl_scene_corridor.py')
            subprocess.run(['python3', script, '--clear'], capture_output=True)
            time.sleep(1.0)
            # group_order和goal从corridor_config读取，seed控制组内前后顺序
            group_order = getattr(self, '_corridor_group_order', 'ABC')
            goal_pos    = getattr(self, '_corridor_goal_pos', 'mid')
            subprocess.run(['python3', script,
                            '--group-order', group_order,
                            '--goal', goal_pos,
                            '--seed', str(seed)], capture_output=True)
        else:
            script = os.path.join(os.path.dirname(__file__), 'rl_scene.py')
            subprocess.run(['python3', script, '--clear'], capture_output=True)
            time.sleep(1.0)
            subprocess.run(['python3', script, '--level', str(self.level),
                            '--seed', str(seed)], capture_output=True)
        try:
            with open('/tmp/rl_layout.json') as f:
                layout = json.load(f)
            # 走廊模式下同时读取边界信息
            if self.level == 99:
                corridor = layout.get('corridor', {})
                self._corridor_y_min = corridor.get('y_min', -7.0)
                self._corridor_y_max = corridor.get('y_max',  7.0)
            g = layout['goal']
            if self.level == 99:
                obs_list = layout.get('obstacles', [])
                order    = layout.get('group_order', '?')
                print(f'  [地图] 组序={order} '
                    f'c1=({obs_list[0]["x"]:.1f},{obs_list[0]["y"]:.1f}) '
                    f'goal=({float(g["x"]):.1f},{float(g["y"]):.1f})')
            return float(g['x']), float(g['y'])
        except Exception as e:
            print(f'⚠️  读取goal失败: {e}，使用默认(10,0)')
            return 10.0, 0.0

    def _reset_robot_pose(self):
        cmd = (
            'ign service -s /world/diff_drive/set_pose '
            '--reqtype ignition.msgs.Pose '
            '--reptype ignition.msgs.Boolean '
            '--timeout 3000 '
            "--req 'name: \"vehicle_blue\" "
            'position: {x: 0, y: 0, z: 0.325} '
            "orientation: {w: 1, x: 0, y: 0, z: 0}'"
        )
        subprocess.run(cmd, shell=True, capture_output=True)

    def _wait_robot_stop(self, timeout=5.0):
        start = time.time()
        while time.time() - start < timeout:
            self._node.spin_once()
            state = self._node.get_state()
            if state is not None:
                obs = self._build_obs(state)
                if float(obs[72]) < 0.05:
                    return
            time.sleep(0.1)

    # def _sync_goal(self):
    #     start = time.time()
    #     while time.time() - start < GOAL_SYNC_TIMEOUT:
    #         self._node.publish_goal(self._goal_x, self._goal_y)
    #         self._node.spin_once()
    #         state = self._node.get_state()
    #         if state is not None:
    #             curr = state.current_goal
    #             if (len(curr) >= 2
    #                     and abs(float(curr[0]) - self._goal_x) < 0.05
    #                     and abs(float(curr[1]) - self._goal_y) < 0.05):
    #                 return
    #         time.sleep(0.1)
    #     print(f'⚠️  goal握手超时({GOAL_SYNC_TIMEOUT}s)，继续训练')
    def _sync_goal(self):
        start = time.time()
        time.sleep(0.5)          # 先等0.5秒让state_builder稳定
        while time.time() - start < GOAL_SYNC_TIMEOUT:
            self._node.publish_goal(self._goal_x, self._goal_y)
            for _ in range(5):
                self._node.spin_once()
                time.sleep(0.05)
            state = self._node.get_state()
            if state is not None:
                curr = state.current_goal
                if (len(curr) >= 2
                        and abs(float(curr[0]) - self._goal_x) < 0.5
                        and abs(float(curr[1]) - self._goal_y) < 0.5):
                    return
        print(f'⚠️  goal握手超时({GOAL_SYNC_TIMEOUT}s)，继续训练')
