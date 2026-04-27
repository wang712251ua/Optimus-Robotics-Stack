"""
rule_based_expert.py
====================
Rule-based 专家控制器（IL 数据采集专用）

设计原则：
  - 只基于 State S.obs 中机器人能看到的信息做决策
    （depth_sectors 5维 + goal_relative 3维）
  - 不使用任何"上帝视角"信息（无全局地图、无障碍物全局坐标）
  - 动作平滑、确定性强，保证 IL 数据质量

决策逻辑（三层优先级）：
  P1 紧急避障：任意扇区距离 < DANGER_DIST → 强转向
  P2 障碍物规避：前方扇区距离 < AVOID_DIST → 向更开阔侧转向
  P3 目标导航：无障碍时，根据 goal_relative 角度调整朝向

obs 字段对齐（state_builder_v4.py，宪法冻结）：
  depth_sectors [0:5]   = [前, 右前, 左前, 右, 左]，已归一化 [0,1]
  goal_relative [0:3]   = [dist/10, sin(angle), cos(angle)]
  说明：angle 是 goal 相对机器人朝向的偏角
        sin > 0 表示 goal 在机器人左侧
        sin < 0 表示 goal 在机器人右侧

⚠️ state_builder 建议修改（不影响本脚本运行，但影响训练质量）：
  robot_state[1] heading 当前为 [-π, π]，建议改为 heading/math.pi → [-1,1]
  修改位置：state_builder_v4.py 第 _publish 方法
    msg.robot_state = [linear_v, heading / math.pi, angular_v]

运行方式：
  本文件不独立运行，由 collect_expert.py 实例化调用
  也可单独测试：python3 rule_based_expert.py
"""

import numpy as np


# ==============================================================================
# 配置参数（根据场景调整，不影响网络结构）
# ==============================================================================

# --- 距离阈值（depth_sectors 已归一化，0=最近 1=10m）---
DANGER_DIST = 0.15   # < 1.2m：紧急避障，强转向
AVOID_DIST  = 0.24   # < 2.0m：普通规避，开始转向

# --- 目标角度阈值（goal_relative[1] = sin(angle)）---
GOAL_ANGLE_THRESH = 0.10   # |sin| < 此值视为"对准目标"，直行

# --- 动作幅度 ---
# 注意：这里是归一化动作值 [-1, 1]，collect_expert.py 发布时乘以物理上限
# MAX_LINEAR_VEL=0.5 m/s，MAX_ANGULAR_VEL=1.0 rad/s（与 optimus_policy_net.py 一致）
SPEED_NORMAL  = 0.9    # 正常前进（×0.5 = 0.35 m/s）
SPEED_SLOW    = 0.4    # 规避时减速（×0.5 = 0.20 m/s）
SPEED_STOP    = 0.0    # 紧急停止

TURN_STRONG   = 0.9    # 紧急转向（×1.0 = 0.9 rad/s）
TURN_MEDIUM   = 0.55   # 普通规避转向
TURN_GENTLE   = 0.15   # 目标对准微调

# --- 扇区索引（与 lidar_processor.py 扇区顺序对齐）---
FRONT      = 0
FRONT_RIGHT = 1
FRONT_LEFT  = 2
RIGHT      = 3
LEFT       = 4


# ==============================================================================
# 专家控制器
# ==============================================================================

class RuleBasedExpert:
    """
    基于规则的专家控制器。
    输入：88维 obs 向量（numpy array）
    输出：归一化动作 [linear_x, angular_z] ∈ [-1, 1]

    动作符号约定（与 ROS2 cmd_vel 一致）：
      linear_x  > 0 = 前进
      angular_z > 0 = 左转（逆时针）
      angular_z < 0 = 右转（顺时针）
    """

    def __init__(self):
        # 动作平滑：保存上一帧动作，做简单低通滤波防止数据噪声
        self._prev_action = np.array([0.0, 0.0], dtype=np.float32)
        self._smooth_alpha = 0.6   # 当前帧权重，(1-alpha) 为上帧权重

    def act(self, obs: np.ndarray) -> np.ndarray:
        """
        输入 88维 obs，返回归一化动作 [linear_x, angular_z]。
        obs 格式严格按照 state_builder_v4.py 的 88维顺序。
        """
        assert obs.shape == (88,), f'obs 维度错误: {obs.shape}，期望 (88,)'

        # 提取需要的字段（只用这两组，不碰其他字段）
        depth  = obs[64:69]   # [前, 右前, 左前, 右, 左]，归一化 [0,1]
        goal   = obs[69:72]   # [dist/10, sin(angle), cos(angle)]

        goal_dist = goal[0]    # 距离（归一化）
        goal_sin  = goal[1]    # sin > 0 = goal 在左，< 0 = goal 在右
        # goal_cos  = goal[2]  # 暂不使用

        raw_action = self._decide(depth, goal_dist, goal_sin)
        smooth_action = self._smooth(raw_action)
        return smooth_action

    def _decide(
        self,
        depth: np.ndarray,
        goal_dist: float,
        goal_sin: float,
    ) -> np.ndarray:
        """
        三层优先级决策。
        返回归一化动作 [linear_x, angular_z]，未经平滑。
        """

        # ------------------------------------------------------------------
        # P1：已到达目标 → 停止
        # ------------------------------------------------------------------
        if goal_dist < 0.03:   # dist/10 < 0.03 → 实际 < 0.3m
            return np.array([0.0, 0.0], dtype=np.float32)

        # ------------------------------------------------------------------
        # P2：紧急避障（任意前向扇区极近）
        # ------------------------------------------------------------------
        front_min = min(depth[FRONT], depth[FRONT_RIGHT], depth[FRONT_LEFT])

        if front_min < DANGER_DIST:
            # 判断哪侧更开阔，向开阔侧强转
            left_clear  = depth[LEFT]  + depth[FRONT_LEFT]
            right_clear = depth[RIGHT] + depth[FRONT_RIGHT]

            if left_clear >= right_clear:
                turn = TURN_STRONG    # 左转（正值）
            else:
                turn = -TURN_STRONG   # 右转（负值）

            return np.array([SPEED_STOP, turn], dtype=np.float32)

        # ------------------------------------------------------------------
        # P3：普通避障（前方有障碍但未紧急）
        # ------------------------------------------------------------------
        if front_min < AVOID_DIST:
            left_clear  = depth[LEFT]  + depth[FRONT_LEFT]
            right_clear = depth[RIGHT] + depth[FRONT_RIGHT]

            # 同时考虑 goal 方向：优先向 goal 方向的开阔侧转
            goal_bias = np.sign(goal_sin) if abs(goal_sin) > 0.1 else 0.0

            if left_clear > right_clear:
                turn = TURN_MEDIUM + 0.1 * goal_bias
            elif right_clear > left_clear:
                turn = -(TURN_MEDIUM + 0.1 * goal_bias)
            else:
                # 两侧一样开阔，按 goal 方向转
                turn = TURN_MEDIUM * np.sign(goal_sin) if abs(goal_sin) > 0.05 \
                       else TURN_MEDIUM  # 默认左转

            turn = float(np.clip(turn, -1.0, 1.0))
            return np.array([SPEED_SLOW, turn], dtype=np.float32)

        # ------------------------------------------------------------------
        # P4：目标导航（无障碍，调整朝向）
        # ------------------------------------------------------------------
        if abs(goal_sin) > GOAL_ANGLE_THRESH:
            # 偏离目标方向，温和转向
            turn = float(np.clip(goal_sin * 0.8, -TURN_GENTLE * 2, TURN_GENTLE * 2))
            return np.array([SPEED_NORMAL, turn], dtype=np.float32)
        else:
            # 对准目标，直行
            return np.array([SPEED_NORMAL, 0.0], dtype=np.float32)

    def _smooth(self, raw: np.ndarray) -> np.ndarray:
        """
        低通滤波：防止相邻帧动作突变，提升 IL 数据平滑度。
        alpha=0.6：当前帧占 60%，上帧占 40%。
        """
        smoothed = self._smooth_alpha * raw + (1 - self._smooth_alpha) * self._prev_action
        smoothed = smoothed.astype(np.float32)
        self._prev_action = smoothed.copy()
        return smoothed

    def reset(self):
        """每个 episode 开始时调用，清除平滑缓存。"""
        self._prev_action = np.array([0.0, 0.0], dtype=np.float32)


# ==============================================================================
# 动作映射工具（供 collect_expert.py 调用）
# ==============================================================================

MAX_LINEAR_VEL  = 0.5   # m/s，与 optimus_policy_net.py 一致
MAX_ANGULAR_VEL = 1.0   # rad/s

def normalized_to_physical(action_norm: np.ndarray) -> np.ndarray:
    """
    归一化动作 [-1,1] → 物理速度指令 [m/s, rad/s]
    collect_expert.py 发布 /cmd_vel 时调用。
    """
    return np.array([
        float(action_norm[0] * MAX_LINEAR_VEL),
        float(action_norm[1] * MAX_ANGULAR_VEL),
    ], dtype=np.float32)


def physical_to_normalized(action_phys: np.ndarray) -> np.ndarray:
    """
    物理速度指令 → 归一化动作（记录到 h5 时使用归一化值）。
    """
    return np.array([
        float(np.clip(action_phys[0] / MAX_LINEAR_VEL,  -1.0, 1.0)),
        float(np.clip(action_phys[1] / MAX_ANGULAR_VEL, -1.0, 1.0)),
    ], dtype=np.float32)


# ==============================================================================
# 单独测试（不依赖 ROS2）
# ==============================================================================

if __name__ == '__main__':
    import json

    expert = RuleBasedExpert()

    print('=== RuleBasedExpert 逻辑验证 ===\n')

    def make_obs(depth_sectors, goal_dist, goal_sin):
        """构造最小测试 obs（88维，其余字段全零）"""
        obs = np.zeros(88, dtype=np.float32)
        obs[64:69] = depth_sectors          # depth_sectors
        obs[69] = goal_dist                 # goal dist/10
        obs[70] = goal_sin                  # goal sin(angle)
        obs[71] = np.sqrt(1 - goal_sin**2)  # goal cos(angle)
        return obs

    cases = [
        {
            'name': '已到达目标',
            'depth': [1.0, 1.0, 1.0, 1.0, 1.0],
            'goal_dist': 0.02, 'goal_sin': 0.0,
            'expect': '停止 [0, 0]',
        },
        {
            'name': '前方紧急危险，左侧开阔',
            'depth': [0.10, 0.12, 0.11, 0.8, 0.9],
            'goal_dist': 0.5, 'goal_sin': 0.1,
            'expect': '停止+强左转 [0, +]',
        },
        {
            'name': '前方紧急危险，右侧开阔',
            'depth': [0.10, 0.12, 0.11, 0.9, 0.3],
            'goal_dist': 0.5, 'goal_sin': -0.3,
            'expect': '停止+强右转 [0, -]',
        },
        {
            'name': '前方普通障碍，goal 在左',
            'depth': [0.25, 0.28, 0.26, 0.8, 0.7],
            'goal_dist': 0.4, 'goal_sin': 0.5,
            'expect': '减速+中等转向',
        },
        {
            'name': '无障碍，goal 偏左',
            'depth': [0.9, 0.8, 0.85, 0.9, 0.88],
            'goal_dist': 0.3, 'goal_sin': 0.4,
            'expect': '正常速度+轻微左转',
        },
        {
            'name': '无障碍，对准目标',
            'depth': [0.9, 0.8, 0.85, 0.9, 0.88],
            'goal_dist': 0.3, 'goal_sin': 0.05,
            'expect': '直行 [+, 0]',
        },
    ]

    all_pass = True
    for c in cases:
        expert.reset()
        obs = make_obs(c['depth'], c['goal_dist'], c['goal_sin'])
        action = expert.act(obs)
        phys   = normalized_to_physical(action)

        # 平滑后第一帧会衰减，再跑一帧拿稳态
        action = expert.act(obs)
        phys   = normalized_to_physical(action)

        print(f"场景: {c['name']}")
        print(f"  期望: {c['expect']}")
        print(f"  归一化: linear={action[0]:+.3f}  angular={action[1]:+.3f}")
        print(f"  物理值: {phys[0]:+.3f} m/s  {phys[1]:+.3f} rad/s")
        print()

    # 平滑度检验：连续10帧直行场景，动作方差应 < 0.01
    expert.reset()
    obs_straight = make_obs([0.9]*5, 0.3, 0.05)
    actions = [expert.act(obs_straight) for _ in range(10)]
    variance = np.var(actions, axis=0)
    smooth_ok = variance[0] < 0.01 and variance[1] < 0.01
    print(f'平滑度检验（连续直行方差）: linear_var={variance[0]:.5f}  angular_var={variance[1]:.5f}')
    print(f'平滑度: {"✅ 通过" if smooth_ok else "❌ 方差过大"}')

    print('\n=== 验证完成 ===')
    print('此脚本无 ROS2 依赖，可在任何环境直接运行。')
    print('集成到 collect_expert.py 时，每 episode 开始调用 expert.reset()')
