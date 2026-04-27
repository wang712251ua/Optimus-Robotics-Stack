#!/usr/bin/env python3
"""
train_ppo.py
============
PPO主训练脚本（Stable-Baselines3，自定义Policy）

设计：
  - OptimusPolicy：继承SB3 ActorCriticPolicy，嵌入OptimusPolicyNet架构
  - IL权重精确加载：backbone + action_head完整映射
  - Backbone冻结保护：初期冻结，成功率>30%后解冻
  - learn(大timesteps) + CurriculumCallback控制Level升级
  - GRPO seed轮换：每G=4个episode用同一seed
  - 混合训练：升级后以mix_ratio概率采样低Level
  - 按Level分开保存模型里程碑

运行方式：
  python3 train_ppo.py                        # 从Level1开始
  python3 train_ppo.py --level 2             # 从Level2开始
  python3 train_ppo.py --resume models/policy_L1_final.zip

产出：
  models/policy_L{N}_20.zip    成功率首达20%（DeepSeek用）
  models/policy_L{N}_40.zip    成功率首达40%（DeepSeek用）
  models/policy_L{N}_final.zip Level升级/结束时
  models/policy_ep{N}.zip      每50000步防崩溃
  data/ppo_trace.h5            训练轨迹
  data/training_log.json       训练日志
"""

import argparse
import json
import os
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from gazebo_env import GazeboEnv
from optimus_policy_net import (OptimusBackbone, OBS_DIM, ACTION_DIM,
                                 LINEAR_SCALE, ANGULAR_SCALE)

# ==============================================================================
# 路径与配置
# ==============================================================================

# MODEL_DIR = os.path.join(os.path.dirname(__file__), '../models')
STAGE     = os.environ.get('TRAIN_STAGE', 'stage1')
MODEL_DIR = os.path.join(os.path.dirname(__file__), '../models', STAGE)
LOG_PATH  = os.path.join(os.path.dirname(__file__), '../data/training_log.json')
IL_WEIGHTS = os.path.join(os.path.dirname(__file__),
                           '../data/il_weights/policy_il.pth')

# Curriculum
#LEVELS                      = [1, 2, 3]
LEVELS                      = [1]
MAX_TIMESTEPS_PER_LEVEL     = 400000
# MAX_TIMESTEPS_PER_LEVEL     = 3000
# SUCCESS_WINDOW              = 20
# UPGRADE_THRESHOLD           = 0.75
# EARLY_STOP_THRESHOLD        = 0.80
# MIN_EPISODES_BEFORE_UPGRADE = 200
SUCCESS_WINDOW       = 20
UPGRADE_THRESHOLD    = 0.70   # 20次里14次=70%
EARLY_STOP_THRESHOLD = 0.85   # 同上，达到就停
MIN_EPISODES_BEFORE_UPGRADE = 20  # 至少跑20次才判断

# GRPO seed轮换
GRPO_G = 4

# 混合训练
MIX_RATIO = 0.2

# 碰撞阶段切换
PHASE2_THRESHOLD = 0.50

# Backbone解冻阈值
# BACKBONE_UNFREEZE_THRESHOLD = 0.30
BACKBONE_UNFREEZE_THRESHOLD = 0.7  # 阶段1：永远不解冻

# 防崩溃保存间隔（步数）
SAVE_FREQ  = 50000
CHECK_FREQ = 512
# 阶段3解冻后缓冲期配置
BACKBONE_BUFFER_EPISODES = 50   # 解冻后给50个episode适应期
FINAL_SUCCESS_WINDOW     = 20   # 解冻后成功率统计窗口
FINAL_SR_THRESHOLD       = 0.70 # 解冻后达到70%保存完整模型

# PPO超参数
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
# 自定义SB3 Policy
# ==============================================================================

class OptimusFeatureExtractor(BaseFeaturesExtractor):
    """
    把OptimusBackbone嵌入SB3特征提取器。
    输入88维obs → 输出128维特征。
    """

    def __init__(self, observation_space: gym.spaces.Box):
        super().__init__(observation_space, features_dim=128)
        self.backbone = OptimusBackbone(input_dim=OBS_DIM)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.backbone(obs)


class OptimusPolicy(ActorCriticPolicy):
    """
    自定义SB3 Policy：
      特征提取：OptimusBackbone（88→128）
      Actor：    action_head（128→64→2，无Tanh，SB3处理分布）
      Critic：   value_head（128→1）
      GRPO adapter槽位保留
    """

    def __init__(self, observation_space, action_space,
                 lr_schedule, **kwargs):
        kwargs['features_extractor_class']  = OptimusFeatureExtractor
        kwargs['features_extractor_kwargs'] = {}
        kwargs['net_arch']                  = []  # 禁用SB3默认mlp_extractor层
        super().__init__(observation_space, action_space,
                         lr_schedule, **kwargs)

        # 替换SB3默认的action/value网络
        self.action_net = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, ACTION_DIM),
            # 不加Tanh：SB3的DiagGaussianDistribution自己处理
        )
        self.value_net = nn.Linear(128, 1)

        # GRPO adapter槽位（Phase5为None，xAI项目填入）
        self.grpo_adapter = None

        # 初始冻结backbone，保护IL表征
        for p in self.features_extractor.backbone.parameters():
            p.requires_grad = False
        print('🔒 Backbone已冻结（成功率>30%后自动解冻）')

    def _load_il_weights(self):
        """精确加载IL预训练权重：backbone + action_head。"""
        if not os.path.exists(IL_WEIGHTS):
            print(f'⚠️  IL权重不存在: {IL_WEIGHTS}，随机初始化')
            return

        il_state = torch.load(IL_WEIGHTS, map_location='cpu',
                              weights_only=True)

        # ── Backbone权重 ─────────────────────────────────────────────────────
        bb_state = {k.replace('backbone.', ''): v
                    for k, v in il_state.items()
                    if k.startswith('backbone.')}
        missing, unexpected = self.features_extractor.backbone.load_state_dict(
            bb_state, strict=False)
        if missing:
            print(f'  backbone缺少: {missing}')
        if unexpected:
            print(f'  backbone多余: {unexpected}')
        print(f'  ✅ backbone权重加载完成')

        # ── action_head权重 ───────────────────────────────────────────────────
        # IL action_head: 0=Linear(128→64), 1=ReLU, 2=Linear(64→2), 3=Tanh
        # 我们的action_net: 0=Linear(128→64), 1=ReLU, 2=Linear(64→2)
        ah_map = {
            '0.weight': 'action_head.0.weight',
            '0.bias':   'action_head.0.bias',
            '2.weight': 'action_head.2.weight',
            '2.bias':   'action_head.2.bias',
        }
        loaded, skipped = [], []
        action_net_params = dict(self.action_net.named_parameters())

        for our_key, il_key in ah_map.items():
            if il_key not in il_state:
                skipped.append(f'{our_key}(IL中不存在:{il_key})')
                continue
            param = action_net_params.get(our_key)
            if param is None:
                skipped.append(f'{our_key}(本地不存在)')
                continue
            val = il_state[il_key]
            if param.shape != val.shape:
                skipped.append(f'{our_key}(shape不匹配:{param.shape}≠{val.shape})')
                continue
            with torch.no_grad():
                param.copy_(val)
            loaded.append(our_key)

        print(f'  ✅ action_head加载: {loaded}')
        if skipped:
            print(f'  ⚠️  跳过: {skipped}')

        print(f'✅ IL权重加载完成: {IL_WEIGHTS}')

# ==============================================================================
# 辅助函数
# ==============================================================================

def save_model(model: PPO, tag: str) -> str:
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, f'policy_{tag}.zip')
    model.save(path)
    print(f'💾 模型已保存: policy_{tag}.zip')
    return path


def load_log() -> dict:
    if os.path.exists(LOG_PATH):
        try:
            with open(LOG_PATH) as f:
                return json.load(f)
        except Exception:
            pass
    return {'levels': {}, 'total_timesteps': 0}


def save_log(log: dict):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, 'w') as f:
        json.dump(log, f, indent=2)

# ==============================================================================
# CurriculumCallback
# ==============================================================================

class CurriculumCallback(BaseCallback):
    """
    每步检查：
      - episode结束时更新统计（dones兼容SB3不同版本）
      - success只统计当前目标Level（过滤混合训练的低Level）
      - GRPO seed轮换
      - 混合训练Level切换
      - 碰撞阶段切换
      - Backbone解冻
      - 里程碑模型保存
      - 防崩溃定期保存
      - Level升级条件检查
    """

    def __init__(self, env: GazeboEnv, level: int, log: dict):
        super().__init__(verbose=0)
        self.env             = env
        self.current_level   = level
        self.log             = log
        self.success_window  = deque(maxlen=SUCCESS_WINDOW)
        self.milestones_done = set()
        self.episode_count   = 0
        self._upgrade_done   = False
        self._backbone_unfrozen = False
        self._backbone_unfrozen_ep   = 0
        self._final_success_window   = deque(maxlen=FINAL_SUCCESS_WINDOW)
        self._phase3_done            = False

        key = str(level)
        if key not in self.log['levels']:
            self.log['levels'][key] = {
                'episodes': 0, 'successes': 0,
                'milestones': {}, 'timesteps': 0,
            }

    def _on_step(self) -> bool:

        # ── episode结束检测（兼容SB3不同版本的dones key）────────────────────
        _dones = self.locals.get('dones',
                  self.locals.get('done', [False]))
        episode_ended = (_dones[0] if hasattr(_dones, '__len__')
                         else bool(_dones))

        if episode_ended:
            infos   = self.locals.get('infos', [{}])
            info    = infos[0] if infos else {}
            success = bool(info.get('done_success', False))

            # success只统计当前目标Level，过滤混合训练的低Level
            if self.env.level == self.current_level:
                self.success_window.append(int(success))

            self.episode_count += 1

            # 更新log
            key = str(self.current_level)
            self.log['levels'][key]['episodes']  += 1
            self.log['levels'][key]['successes'] += int(success)
            self.log['levels'][key]['timesteps']  = self.num_timesteps

            # GRPO seed轮换：每G个episode换地图
            group_id = self.episode_count // GRPO_G
            self.env._next_seed = self.current_level * 1000 + group_id

            # 混合训练
            import random
            if self.current_level > 1 and self.current_level < 10 and random.random() < MIX_RATIO:
                mix_level = random.randint(1, self.current_level - 1)
                self.env.level     = mix_level
                self.env.max_steps = {0: 600, 1: 1200, 11: 800, 2: 1200, 3: 1500}[mix_level]
            else:
                self.env.level     = self.current_level
                self.env.max_steps = {0: 600, 1: 1200, 11: 800, 2: 1200, 3: 1500}[self.current_level]

        # 当前成功率
        sr = (sum(self.success_window) / len(self.success_window)
              if self.success_window else 0.0)

        # ── 碰撞阶段切换 ─────────────────────────────────────────────────────
        if sr > PHASE2_THRESHOLD and self.env.collision_phase == 1:
            self.env.collision_phase = 2
            print(f'\n  ⚡ 碰撞→阶段2（sr={sr:.1%}）')

        # ── Backbone解冻（通用写法，不依赖网络内部结构）─────────────────────
        if (not self._backbone_unfrozen
                and sr > BACKBONE_UNFREEZE_THRESHOLD
                and hasattr(self.model.policy, 'features_extractor')
                and any(not p.requires_grad
                        for p in self.model.policy.features_extractor
                                               .backbone.parameters())):
            for p in self.model.policy.features_extractor.backbone.parameters():
                p.requires_grad = True
            self._backbone_unfrozen = True
            print(f'\n  🔓 Backbone解冻（sr={sr:.1%}）')

        # ── 里程碑保存 ───────────────────────────────────────────────────────
        for threshold, tag in [(0.20, '20'), (0.40, '40')]:
            key_m = f'L{self.current_level}_{tag}'
            if sr >= threshold and key_m not in self.milestones_done:
                path = save_model(self.model, f'L{self.current_level}_{tag}')
                self.milestones_done.add(key_m)
                self.log['levels'][str(self.current_level)]['milestones'][tag] = path
                save_log(self.log)
                print(f'  🏆 里程碑: Level{self.current_level} sr达{threshold:.0%}')

        # ── 防崩溃定期保存 ───────────────────────────────────────────────────
        if self.num_timesteps > 0 and self.num_timesteps % SAVE_FREQ == 0:
            save_model(self.model, f'ep{self.num_timesteps}')

        # ── 日志打印 ─────────────────────────────────────────────────────────
        if self.num_timesteps % (CHECK_FREQ * 10) < CHECK_FREQ:
            print(f'  [L{self.current_level} '
                  f'steps={self.num_timesteps} ep={self.episode_count}] '
                  f'sr={sr:.1%} phase={self.env.collision_phase} '
                  f'backbone={"unfrozen" if self._backbone_unfrozen else "frozen"}')

        # ── 升级条件 ─────────────────────────────────────────────────────────
        # if (not self._upgrade_done
        #         and self.episode_count >= MIN_EPISODES_BEFORE_UPGRADE):

        #     if sr >= EARLY_STOP_THRESHOLD:
        #         print(f'\n  🚀 Early stop: sr={sr:.1%}，提前升级')
        #         self._upgrade_done = True
        #         return False

        #     if (sr >= UPGRADE_THRESHOLD
        #             and len(self.success_window) == SUCCESS_WINDOW):
        #         print(f'\n  ✅ 升级条件: sr={sr:.1%}')
        #         self._upgrade_done = True
        #         return False
        # 改成（替换整个升级条件块）
        # ── 升级条件 ─────────────────────────────────────────────────────────
        if self._backbone_unfrozen:
            # backbone已解冻，计入缓冲期
            if episode_ended:
                self._backbone_unfrozen_ep += 1

            # 缓冲期结束后开始计入最终成功窗口
            if (self._backbone_unfrozen_ep > BACKBONE_BUFFER_EPISODES
                    and episode_ended
                    and self.env.level == self.current_level):
                self._final_success_window.append(int(success))

            final_sr = (sum(self._final_success_window) /
                        len(self._final_success_window)
                        if self._final_success_window else 0.0)

            # 日志里额外打印最终成功率
            if self.num_timesteps % (CHECK_FREQ * 10) < CHECK_FREQ:
                buf_remaining = max(0, BACKBONE_BUFFER_EPISODES
                                    - self._backbone_unfrozen_ep)
                print(f'  [阶段3] 缓冲剩余={buf_remaining}ep '
                    f'final_sr={final_sr:.1%}({len(self._final_success_window)}'
                    f'/{FINAL_SUCCESS_WINDOW})')

            # 最终保存条件
            if (not self._phase3_done
                    and len(self._final_success_window) == FINAL_SUCCESS_WINDOW
                    and final_sr >= FINAL_SR_THRESHOLD):
                save_model(self.model, f'L{self.current_level}_full')
                self.log['levels'][str(self.current_level)]['milestones']['full'] = \
                    os.path.join(MODEL_DIR, f'policy_L{self.current_level}_full.zip')
                save_log(self.log)
                print(f'\n  🎯 阶段3完成：解冻后sr={final_sr:.1%}，保存完整模型')
                self._phase3_done = True
                return False

        elif (not self._upgrade_done
                and self.episode_count >= MIN_EPISODES_BEFORE_UPGRADE):
            # backbone未解冻阶段，正常升级判断
            if sr >= EARLY_STOP_THRESHOLD:
                print(f'\n  🚀 Early stop: sr={sr:.1%}，提前升级')
                self._upgrade_done = True
                return False

            if (sr >= UPGRADE_THRESHOLD
                    and len(self.success_window) == SUCCESS_WINDOW):
                print(f'\n  ✅ 升级条件: sr={sr:.1%}')
                self._upgrade_done = True
                return False

        if self.num_timesteps >= MAX_TIMESTEPS_PER_LEVEL:
            print(f'\n  ⏱️  Level{self.current_level} 达最大步数，强制升级')
            self._upgrade_done = True
            return False

        return True

# ==============================================================================
# 主训练流程
# ==============================================================================

def train(start_level: int = 1, resume_path: str = None):
    log = load_log()
    os.makedirs(MODEL_DIR, exist_ok=True)

    for level in LEVELS:
        if level < start_level:
            continue

        print(f'\n{"="*60}')
        print(f'  Level {level} 训练开始')
        print(f'  max_steps={MAX_TIMESTEPS_PER_LEVEL} '
              f'upgrade={UPGRADE_THRESHOLD:.0%} '
              f'early_stop={EARLY_STOP_THRESHOLD:.0%}')
        print(f'{"="*60}')

        env = GazeboEnv(level=level, collision_phase=1)

        # ── 模型初始化 ────────────────────────────────────────────────────────
        if resume_path and os.path.exists(resume_path):
            print(f'📂 续训: {resume_path}')
            model = PPO.load(resume_path, env=env, **PPO_PARAMS)
            model.num_timesteps = 0
            resume_path = None
            if hasattr(model.policy, 'features_extractor'):
                for p in model.policy.features_extractor.backbone.parameters():
                    p.requires_grad = False
                print('🔒 resume后重新冻结backbone')

        else:
            prev = os.path.join(MODEL_DIR, f'policy_L{level-1}_final.zip')
            if level > 1 and os.path.exists(prev):
                print(f'📂 加载上一Level: policy_L{level-1}_final.zip')
                model = PPO.load(prev, env=env, **PPO_PARAMS)
                model.num_timesteps = 0   # 重置，防止继承旧值触发升级
                if hasattr(model.policy, 'features_extractor'):
                    for p in model.policy.features_extractor.backbone.parameters():
                        p.requires_grad = False
                    print('🔒 加载上一Level后重新冻结backbone')

            else:
                print('🆕 从零初始化（加载IL权重）')
                model = PPO(OptimusPolicy, env, **PPO_PARAMS)
                model.policy._load_il_weights()

        # ── 训练 ──────────────────────────────────────────────────────────────
        callback = CurriculumCallback(env=env, level=level, log=log)

        model.learn(
            total_timesteps     = MAX_TIMESTEPS_PER_LEVEL,
            callback            = callback,
            reset_num_timesteps = (level == start_level
                                   and resume_path is None),
            progress_bar        = True,
        )

        # ── Level结束保存 ─────────────────────────────────────────────────────
        path = save_model(model, f'L{level}_final')
        key  = str(level)
        if key not in log['levels']:
            log['levels'][key] = {'milestones': {}}
        log['levels'][key]['milestones']['final'] = path
        log['total_timesteps'] = (log.get('total_timesteps', 0)
                                  + callback.num_timesteps)
        save_log(log)

        env.close()
        print(f'\n✅ Level {level} 完成')

    print('\n🎉 全部训练完成！')

# ==============================================================================
# CLI
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description='PPO Curriculum训练')
    parser.add_argument('--level', type=int, default=0, choices=[0, 1, 2, 3, 11])
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()

    print('='*60)
    print('Phase5 Step5 — PPO Curriculum训练')
    print(f'  起始Level : {args.level}')
    print(f'  续训模型  : {args.resume or "无（从零开始）"}')
    print(f'  每Level上限: {MAX_TIMESTEPS_PER_LEVEL} steps')
    print('='*60)

    train(start_level=args.level, resume_path=args.resume)


if __name__ == '__main__':
    main()
