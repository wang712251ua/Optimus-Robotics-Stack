#!/usr/bin/env python3
"""
train_ppo.py  （批次版）
========================
每次运行固定跑 EPISODES_PER_RUN 个episode，然后保存模型和数据退出。
人工决定下一批的参数（冻结/解冻、collision_phase、resume哪个模型）。

使用方式：
  # 每次运行前只修改下面"批次参数"区域的几个值
  # 然后运行：
  TRAIN_STAGE=stage3 python3 train_ppo.py

批次参数说明：
  BATCH_ID         当前批次编号，如 'batch001'
  RESUME_MODEL     上一批模型路径，第一批填 None 或 IL模型路径
  BACKBONE_FROZEN  True=冻结backbone，False=解冻（端到端微调）
  COLLISION_PHASE  1=碰撞不done，2=碰撞done
  LEVEL            地图难度（0=无障碍, 11=1辆固定, 1=3辆随机, 2=S弯, 3=围栏）
  EPISODES_PER_RUN 本批跑多少个episode（建议20）
"""

import json
import os
from collections import deque
import time

import torch
import torch.nn as nn
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from gazebo_env import GazeboEnv
from optimus_policy_net import OptimusBackbone, OBS_DIM, ACTION_DIM

# ==============================================================================
# ★★★ 每次运行前只改这里 ★★★
# ==============================================================================

BATCH_ID        = 'batch012'                                        # 当前批次编号
# RESUME_MODEL    = None                                             # 上一批模型路径，None=从零开始或加载IL
RESUME_MODEL    = '../models/stage6/policy_batch011_final.zip'   # 上一批模型路径，None=从零开始或加载IL
BACKBONE_FROZEN = True                                              # True=冻结backbone，False=解冻
COLLISION_PHASE = 2                                                 # 1=探索期(不done)，2=稳固期(done)
LEVEL           = 99                                                 # 地图Level
EPISODES_PER_RUN = 16                                               # 本批跑多少个episode
import random as _random
CORRIDOR_GROUP_ORDER = ''.join(_random.choices(['A','B','C'], k=3))
CORRIDOR_GOAL_POS    = 'near'   # 目标位置：near/mid/far

# ==============================================================================
# 固定参数（不需要每次改）
# ==============================================================================

STAGE     = os.environ.get('TRAIN_STAGE', 'stage3')
MODEL_DIR = os.path.join(os.path.dirname(__file__), '../models', STAGE)
DATA_DIR  = os.path.join(os.path.dirname(__file__), '../data', STAGE, BATCH_ID)
LOG_PATH  = os.path.join(os.path.dirname(__file__), '../data', STAGE, 'training_log.json')
IL_WEIGHTS = os.path.join(os.path.dirname(__file__),
                           '../data/il_weights/policy_il.pth')

MAX_STEPS_MAP = {0: 600, 11: 1000, 1: 1200, 2: 1500, 3: 2000, 99: 2000}
GRPO_G = 4

PPO_PARAMS = dict(
    learning_rate   = 3e-4,
    n_steps         = 512,
    batch_size      = 64,
    n_epochs        = 10,
    gamma           = 0.99,
    gae_lambda      = 0.95,
    clip_range      = 0.2,
    ent_coef        = 0.01,
    use_sde         = False,
    verbose         = 1,
    tensorboard_log = os.path.join(os.path.dirname(__file__), '../tb_logs'),
)

# ==============================================================================
# 自定义Policy（与之前版本一致）
# ==============================================================================

class OptimusFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Box):
        super().__init__(observation_space, features_dim=128)
        self.backbone = OptimusBackbone(input_dim=OBS_DIM)

    def forward(self, obs):
        return self.backbone(obs)


class OptimusPolicy(ActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, **kwargs):
        kwargs['features_extractor_class']  = OptimusFeatureExtractor
        kwargs['features_extractor_kwargs'] = {}
        kwargs['net_arch']                  = []
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

        self.action_net = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, ACTION_DIM),
        )
        self.value_net    = nn.Linear(128, 1)
        self.grpo_adapter = None

    def _load_il_weights(self):
        if not os.path.exists(IL_WEIGHTS):
            print(f'⚠️  IL权重不存在: {IL_WEIGHTS}，随机初始化')
            return
        il_state = torch.load(IL_WEIGHTS, map_location='cpu', weights_only=True)

        bb_state = {k.replace('backbone.', ''): v
                    for k, v in il_state.items() if k.startswith('backbone.')}
        missing, _ = self.features_extractor.backbone.load_state_dict(
            bb_state, strict=False)
        if missing:
            print(f'  backbone缺少: {missing}')
        print('  ✅ backbone权重加载完成')

        ah_map = {'0.weight': 'action_head.0.weight',
                  '0.bias':   'action_head.0.bias',
                  '2.weight': 'action_head.2.weight',
                  '2.bias':   'action_head.2.bias'}
        loaded, skipped = [], []
        params = dict(self.action_net.named_parameters())
        for our_key, il_key in ah_map.items():
            if il_key not in il_state:
                skipped.append(our_key); continue
            p = params.get(our_key)
            if p is None or p.shape != il_state[il_key].shape:
                skipped.append(our_key); continue
            with torch.no_grad():
                p.copy_(il_state[il_key])
            loaded.append(our_key)
        print(f'  ✅ action_head加载: {loaded}')
        if skipped:
            print(f'  ⚠️  跳过: {skipped}')
        print(f'✅ IL权重加载完成')

# ==============================================================================
# 简化版Callback：跑满EPISODES_PER_RUN就停
# ==============================================================================

class BatchCallback(BaseCallback):

    def __init__(self, env: GazeboEnv):
        super().__init__(verbose=0)
        self.env           = env
        self.episode_count = 0
        self.success_count = 0
        self.success_window = deque(maxlen=20)

    def _on_step(self) -> bool:
        _dones = self.locals.get('dones',
                  self.locals.get('done', [False]))
        episode_ended = (_dones[0] if hasattr(_dones, '__len__')
                         else bool(_dones))

        if episode_ended:
            infos   = self.locals.get('infos', [{}])
            info    = infos[0] if infos else {}
            success = bool(info.get('done_success', False))
            self.success_window.append(int(success))
            if success:
                self.success_count += 1
            self.episode_count += 1
            if self.episode_count % GRPO_G == 0:
                import random
                new_order = ''.join(random.choices(['A','B','C'], k=3))
                new_seed   = self.episode_count * 7 + int(time.time()) % 1000
                self.env._corridor_group_order = new_order
                self.env._next_seed            = new_seed
                print(f'  🎲 ep={self.episode_count} 新组序={new_order} 新seed={new_seed}')

            sr = (sum(self.success_window) / len(self.success_window)
                  if self.success_window else 0.0)

            print(f'  [batch={BATCH_ID} ep={self.episode_count}/{EPISODES_PER_RUN}] '
                f'success={self.success_count}/{self.episode_count} '
                f'{"✅" if success else "❌"} '
                f'backbone={"frozen" if BACKBONE_FROZEN else "unfrozen"}')

            # 跑满就停
            if self.episode_count >= EPISODES_PER_RUN:
                print(f'\n  ✅ 本批{EPISODES_PER_RUN}个episode完成')
                print(f'  最终成功率: {sr:.1%} ({self.success_count}/{self.episode_count})')
                return False

        return True

# ==============================================================================
# 辅助函数
# ==============================================================================

def save_model(model, tag):
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, f'policy_{tag}.zip')
    model.save(path)
    print(f'💾 模型已保存: {path}')
    return path


def update_log(success_count, episode_count):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    log = {}
    if os.path.exists(LOG_PATH):
        try:
            with open(LOG_PATH) as f:
                log = json.load(f)
        except Exception:
            pass

    if 'batches' not in log:
        log['batches'] = {}

    sr = success_count / max(episode_count, 1)
    log['batches'][BATCH_ID] = {
        'level':           LEVEL,
        'episodes':        episode_count,
        'successes':       success_count,
        'backbone_frozen': BACKBONE_FROZEN,
        'collision_phase': COLLISION_PHASE,
        'resume_model':    RESUME_MODEL,
    }
    with open(LOG_PATH, 'w') as f:
        json.dump(log, f, indent=2)
    print(f'📝 日志已更新: {LOG_PATH}')

# ==============================================================================
# 主流程
# ==============================================================================

def train():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    # GazeboEnv用batch专属数据目录
    env = GazeboEnv(level=LEVEL, collision_phase=COLLISION_PHASE,
                    data_dir=DATA_DIR,
                    corridor_group_order=CORRIDOR_GROUP_ORDER,
                    corridor_goal_pos=CORRIDOR_GOAL_POS)

    # ── 模型初始化 ────────────────────────────────────────────────────────────
    if RESUME_MODEL and os.path.exists(RESUME_MODEL):
        print(f'📂 加载模型: {RESUME_MODEL}')
        model = PPO.load(RESUME_MODEL, env=env, **PPO_PARAMS)
        model.num_timesteps = 0
    else:
        print('🆕 从零初始化（加载IL权重）')
        model = PPO(OptimusPolicy, env, **PPO_PARAMS)
        model.policy._load_il_weights()

    # ── Backbone冻结/解冻 ─────────────────────────────────────────────────────
    if hasattr(model.policy, 'features_extractor'):
        for p in model.policy.features_extractor.backbone.parameters():
            p.requires_grad = not BACKBONE_FROZEN
        status = '🔒 冻结' if BACKBONE_FROZEN else '🔓 解冻'
        print(f'{status} Backbone')

    # ── 训练 ──────────────────────────────────────────────────────────────────
    print(f'\n{"="*50}')
    print(f'批次: {BATCH_ID}  Level: {LEVEL}  '
          f'Episodes: {EPISODES_PER_RUN}')
    print(f'Backbone: {"冻结" if BACKBONE_FROZEN else "解冻"}  '
          f'Phase: {COLLISION_PHASE}')
    print(f'{"="*50}\n')

    callback = BatchCallback(env=env)

    model.learn(
        total_timesteps     = EPISODES_PER_RUN * MAX_STEPS_MAP[LEVEL] * 2,
        callback            = callback,
        reset_num_timesteps = True,
        progress_bar        = False,
    )

    # ── 保存 ──────────────────────────────────────────────────────────────────
    save_model(model, f'{BATCH_ID}_final')
    update_log(callback.success_count, callback.episode_count)

    env.close()
    print(f'\n🎉 批次 {BATCH_ID} 完成！')
    print(f'下一批运行前，修改 BATCH_ID / RESUME_MODEL / BACKBONE_FROZEN 等参数')


if __name__ == '__main__':
    train()
