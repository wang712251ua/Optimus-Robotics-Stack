#!/usr/bin/env python3
"""
adapter_train.py
================
Step 2: GRPO-style offline fine-tuning of action_head using Claude semantic scores.

Design:
  - Load batch006 trajectories from ppo_trace.h5
  - Load Claude scores from grpo_trace.json (batch006 only)
  - Compute group-normalized advantage from deepseek_score
  - Freeze backbone, fine-tune action_net only (~8450 params)
  - Loss = policy_gradient + KL_regularization
  - Early stopping on validation loss or KL threshold

Data split (fixed, reproducible):
  - Validation: last group_id of batch006 (g0017)
  - Training:   remaining batch006 groups (g0015, g0016)

Usage:
  cd ~/Robotics/my_scripts/phase6
  python3 adapter_train.py

Output:
  /home/ubuntu/Robotics/my_scripts/phase6/grpo_action_head.pth
  /home/ubuntu/Robotics/my_scripts/phase6/grpo_train_report.json
"""

import json
import sys
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import h5py

# ── 路径配置 ──────────────────────────────────────────────────────────────────
sys.path.insert(0, '/home/ubuntu/Robotics/my_scripts/phase6')

GRPO_TRACE_PATH = Path('/home/ubuntu/Robotics/my_scripts/phase6/grpo_trace.json')
H5_BASE_PATH    = Path('/home/ubuntu/Robotics/data/corridor')
MODEL_PATH      = Path('/home/ubuntu/Robotics/models/corridor/policy_batch006_final.zip')
OUTPUT_HEAD     = Path('/home/ubuntu/Robotics/my_scripts/phase6/grpo_action_head.pth')
REPORT_PATH     = Path('/home/ubuntu/Robotics/my_scripts/phase6/grpo_train_report.json')

# ── 训练参数 ──────────────────────────────────────────────────────────────────
LEARNING_RATE   = 5e-5
WEIGHT_DECAY    = 1e-4
MAX_EPOCHS      = 30
BATCH_SIZE      = 256
BETA_KL         = 0.1          # KL 约束系数
ADV_CLIP        = 2.0          # advantage clip 范围
KL_STOP         = 0.2          # KL 超过此值立即停止
EARLY_STOP_PAT  = 5            # val loss 连续N个epoch不下降则停止

# ── 固定验证组（保证可复现）──────────────────────────────────────────────────
VAL_GROUP       = 'g0017'      # batch006 最后一组，固定不变


# ══════════════════════════════════════════════════════════════════════════════
# Policy definition (must match train_ppo_batch.py exactly)
# ══════════════════════════════════════════════════════════════════════════════

from optimus_policy_net import OptimusBackbone, OBS_DIM, ACTION_DIM
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import gymnasium as gym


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
        self.action_net   = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, ACTION_DIM),
        )
        self.value_net    = nn.Linear(128, 1)
        self.grpo_adapter = None


# ══════════════════════════════════════════════════════════════════════════════
# Dataset
# ══════════════════════════════════════════════════════════════════════════════

class TrajectoryDataset(Dataset):
    """
    帧级数据集：每条样本是一帧 (obs, action, advantage)。
    advantage 是轨迹级别的，广播到该轨迹的每一帧。
    """

    def __init__(self, records: list):
        """
        records: grpo_trace.json 中 batch006 的记录列表，已含 deepseek_score。
        """
        self.obs_list  = []
        self.act_list  = []
        self.adv_list  = []

        # 按 group_id 分组计算 advantage
        groups: dict[str, list] = {}
        for r in records:
            gid = r['group_id']
            if gid not in groups:
                groups[gid] = []
            groups[gid].append(r)

        for gid, group_records in groups.items():
            scores = [r['xai_interface']['deepseek_score'] for r in group_records]
            mean_s = float(np.mean(scores))
            std_s  = float(np.std(scores)) + 1e-6

            for r in group_records:
                # 组内归一化 advantage，clip 防止极端值
                adv = float(np.clip(
                    (r['xai_interface']['deepseek_score'] - mean_s) / std_s,
                    -ADV_CLIP, ADV_CLIP
                ))

                # 从 h5 读取 obs 和 action
                h5_path = H5_BASE_PATH / r['batch'] / 'ppo_trace.h5'
                try:
                    with h5py.File(h5_path, 'r') as f:
                        obs    = f[r['ep_key']]['obs'][:]     # (T, 88)
                        action = f[r['ep_key']]['action'][:]  # (T, 2)
                except Exception as e:
                    print(f'  ⚠️  Failed to read {r["ep_key"]}: {e}')
                    continue

                T = len(obs)
                # advantage 广播到该轨迹每一帧
                adv_arr = np.full(T, adv, dtype=np.float32)

                self.obs_list.append(obs.astype(np.float32))
                self.act_list.append(action.astype(np.float32))
                self.adv_list.append(adv_arr)

        # 合并所有帧
        self.obs    = torch.tensor(np.concatenate(self.obs_list,  axis=0))
        self.action = torch.tensor(np.concatenate(self.act_list,  axis=0))
        self.adv    = torch.tensor(np.concatenate(self.adv_list,  axis=0))

        print(f'  Dataset: {len(self.obs)} frames, '
              f'adv range [{self.adv.min():.3f}, {self.adv.max():.3f}]')

    def __len__(self):
        return len(self.obs)

    def __getitem__(self, idx):
        return self.obs[idx], self.action[idx], self.adv[idx]


# ══════════════════════════════════════════════════════════════════════════════
# Loss computation
# ══════════════════════════════════════════════════════════════════════════════

def compute_loss(model, ref_model, obs_batch, act_batch, adv_batch):
    """
    loss = policy_gradient + KL_regularization

    policy_gradient:
      loss_pg = -(advantage * log_prob).mean()
      高分轨迹帧：advantage>0，鼓励 log_prob 增大
      低分轨迹帧：advantage<0，鼓励 log_prob 减小

    KL_regularization（平方惩罚，始终为正）:
      loss_kl = beta * ((log_prob - log_prob_ref)^2).mean()
      防止新策略偏离 batch006 原始策略太远

    优先尝试解析 KL，失败则用平方近似。
    """
    # 新策略的 log_prob
    dist     = model.policy.get_distribution(obs_batch)
    log_prob = dist.log_prob(act_batch)

    # 参考策略（冻结）的 log_prob
    with torch.no_grad():
        ref_dist     = ref_model.policy.get_distribution(obs_batch)
        log_prob_ref = ref_dist.log_prob(act_batch)

    # Policy gradient loss
    loss_pg = -(adv_batch * log_prob).mean()

    # KL regularization（优先解析 KL，fallback 平方近似）
    try:
        kl = torch.distributions.kl.kl_divergence(
            ref_dist.distribution, dist.distribution
        ).sum(dim=-1)   # DiagGaussian: sum over action dims
        loss_kl = BETA_KL * kl.mean()
        kl_val  = kl.mean().item()
    except Exception:
        loss_kl = BETA_KL * ((log_prob - log_prob_ref) ** 2).mean()
        kl_val  = ((log_prob - log_prob_ref) ** 2).mean().item()

    total_loss = loss_pg + loss_kl
    return total_loss, loss_pg.item(), loss_kl.item(), kl_val


# ══════════════════════════════════════════════════════════════════════════════
# Main training loop
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print('=' * 56)
    print('  adapter_train.py — GRPO-style Action Head Fine-tuning')
    print('=' * 56)

    # 加载 grpo_trace.json，只取 batch006
    with open(GRPO_TRACE_PATH) as f:
        data = json.load(f)

    b6_all = [r for r in data
              if r['batch'] == 'batch006'
              and r['xai_interface']['deepseek_score'] is not None]
    print(f'\n📂 batch006 records: {len(b6_all)}')

    # 按固定规则分组：验证用 VAL_GROUP，训练用其余
    train_records = [r for r in b6_all if r['group_id'] != VAL_GROUP]
    val_records   = [r for r in b6_all if r['group_id'] == VAL_GROUP]
    print(f'   Train groups: {sorted(set(r["group_id"] for r in train_records))}')
    print(f'   Val group:    {VAL_GROUP} ({len(val_records)} records)')

    # 构建数据集
    print('\n📊 Building datasets...')
    train_dataset = TrajectoryDataset(train_records)
    val_dataset   = TrajectoryDataset(val_records)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)

    # 自动检测设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'   Device: {device}')

    # 加载 batch006 模型（训练模型）
    print(f'\n📂 Loading model: {MODEL_PATH}')
    model = PPO.load(
        str(MODEL_PATH),
        custom_objects={'policy_class': OptimusPolicy},
        device=device
    )

    # 加载参考模型（冻结，用于 KL 计算）
    ref_model = PPO.load(
        str(MODEL_PATH),
        custom_objects={'policy_class': OptimusPolicy},
        device=device
    )
    for p in ref_model.policy.parameters():
        p.requires_grad = False
    ref_model.policy.eval()

    # 冻结 backbone 和 value_net，只训练 action_net
    for p in model.policy.features_extractor.parameters():
        p.requires_grad = False
    for p in model.policy.value_net.parameters():
        p.requires_grad = False
    for p in model.policy.action_net.parameters():
        p.requires_grad = True

    trainable = sum(p.numel() for p in model.policy.parameters() if p.requires_grad)
    frozen    = sum(p.numel() for p in model.policy.parameters() if not p.requires_grad)
    print(f'   Trainable params: {trainable:,} (action_net)')
    print(f'   Frozen params:    {frozen:,} (backbone + value_net)')

    # 优化器（只优化 action_net 参数）
    optimizer = torch.optim.Adam(
        [p for p in model.policy.action_net.parameters()],
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    # 训练循环
    print(f'\n🚀 Training for max {MAX_EPOCHS} epochs '
          f'(batch_size={BATCH_SIZE}, lr={LEARNING_RATE})\n')

    history = []
    best_val_loss    = float('inf')
    best_state_dict  = copy.deepcopy(model.policy.action_net.state_dict())
    patience_counter = 0
    stop_reason      = 'max_epochs'

    for epoch in range(1, MAX_EPOCHS + 1):

        # ── 训练 ──────────────────────────────────────────────────────────────
        model.policy.train()
        train_losses = []
        for obs_b, act_b, adv_b in train_loader:
            obs_b = obs_b.to(device)
            act_b = act_b.to(device)
            adv_b = adv_b.to(device)
            optimizer.zero_grad()
            loss, pg, kl_loss, kl_val = compute_loss(
                model, ref_model, obs_b, act_b, adv_b)
            loss.backward()
            # gradient clipping 防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(
                model.policy.action_net.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        train_loss_mean = float(np.mean(train_losses))

        # ── 验证 ──────────────────────────────────────────────────────────────
        model.policy.eval()
        val_losses = []
        val_kls    = []
        with torch.no_grad():
            for obs_b, act_b, adv_b in val_loader:
                obs_b = obs_b.to(device)
                act_b = act_b.to(device)
                adv_b = adv_b.to(device)
                loss, pg, kl_loss, kl_val = compute_loss(
                    model, ref_model, obs_b, act_b, adv_b)
                val_losses.append(loss.item())
                val_kls.append(kl_val)

        val_loss_mean = float(np.mean(val_losses))
        val_kl_mean   = float(np.mean(val_kls))

        epoch_record = {
            'epoch':      epoch,
            'train_loss': round(train_loss_mean, 6),
            'val_loss':   round(val_loss_mean,   6),
            'val_kl':     round(val_kl_mean,     6),
        }
        history.append(epoch_record)

        print(f'  Epoch {epoch:02d}/{MAX_EPOCHS} | '
              f'train={train_loss_mean:.4f} | '
              f'val={val_loss_mean:.4f} | '
              f'kl={val_kl_mean:.4f}')

        # KL 熔断（防止策略崩溃）
        if val_kl_mean > KL_STOP:
            stop_reason = f'kl_threshold ({val_kl_mean:.4f} > {KL_STOP})'
            print(f'\n  ⚠️  KL={val_kl_mean:.4f} exceeded threshold {KL_STOP}, stopping.')
            break

        # Early stopping（保存最佳 val loss 对应的权重）
        if val_loss_mean < best_val_loss:
            best_val_loss   = val_loss_mean
            best_state_dict = copy.deepcopy(model.policy.action_net.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PAT:
                stop_reason = f'early_stopping (patience={EARLY_STOP_PAT})'
                print(f'\n  ✅ Early stopping at epoch {epoch}.')
                break

    # 恢复最佳权重
    model.policy.action_net.load_state_dict(best_state_dict)
    print(f'\n  Best val_loss: {best_val_loss:.6f}')
    print(f'  Stop reason:  {stop_reason}')

    # 保存 action_head 权重
    torch.save(best_state_dict, OUTPUT_HEAD)
    print(f'\n💾 action_head saved: {OUTPUT_HEAD}')

    # 保存训练报告
    report = {
        'model':         str(MODEL_PATH),
        'train_groups':  sorted(set(r['group_id'] for r in train_records)),
        'val_group':     VAL_GROUP,
        'train_frames':  len(train_dataset),
        'val_frames':    len(val_dataset),
        'best_val_loss': best_val_loss,
        'stop_reason':   stop_reason,
        'epochs_ran':    len(history),
        'hyperparams': {
            'lr':           LEARNING_RATE,
            'weight_decay': WEIGHT_DECAY,
            'beta_kl':      BETA_KL,
            'adv_clip':     ADV_CLIP,
            'kl_stop':      KL_STOP,
            'batch_size':   BATCH_SIZE,
        },
        'history': history,
    }
    with open(REPORT_PATH, 'w') as f:
        json.dump(report, f, indent=2)
    print(f'📊 Report saved: {REPORT_PATH}')

    # 快速 sanity check：比较高低分轨迹的 log_prob 变化方向
    print('\n── Sanity check: log_prob shift direction ──')
    model.policy.eval()
    
    # 取 batch006 最高分和最低分的轨迹各一条
    b6_sorted = sorted(b6_all, key=lambda x: x['xai_interface']['deepseek_score'])
    worst  = b6_sorted[0]
    best   = b6_sorted[-1]


    for label, r in [('worst', worst), ('best', best)]:
        h5_path = H5_BASE_PATH / r['batch'] / 'ppo_trace.h5'
        with h5py.File(h5_path, 'r') as f:
            obs    = torch.tensor(f[r['ep_key']]['obs'][:],    dtype=torch.float32).to(device)
            action = torch.tensor(f[r['ep_key']]['action'][:], dtype=torch.float32).to(device)

        with torch.no_grad():
            new_lp = model.policy.get_distribution(obs).log_prob(action).mean().item()
            ref_lp = ref_model.policy.get_distribution(obs).log_prob(action).mean().item()

        delta = new_lp - ref_lp
        score = r['xai_interface']['deepseek_score']
        print(f'  {label:5} (score={score:.3f}): '
              f'ref_lp={ref_lp:.4f} → new_lp={new_lp:.4f} '
              f'delta={delta:+.4f} '
              f'{"✅" if (label=="best" and delta>0) or (label=="worst" and delta<0) else "⚠️"}')

    print('\n✅ adapter_train.py complete')


if __name__ == '__main__':
    main()
