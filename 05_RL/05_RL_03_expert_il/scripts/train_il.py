#!/usr/bin/env python3
"""
train_il.py
===========
Phase5 Step4：行为克隆（Imitation Learning）训练脚本

输入：
  data/expert_trajs_easy.h5    easy 场景专家数据
  data/expert_trajs_medium.h5  medium 场景专家数据（可选）

输出：
  data/il_weights/policy_il.pth      完整模型权重（含 action_head）
  data/il_weights/backbone_il.pth    仅 backbone 权重（RL 初始化用）
  data/il_weights/il_training_report.json

网络对齐说明：
  h5 存储的 action 是归一化值 ∈ [-1, 1]（rule_based_expert 输出）
  OptimusPolicyNet.forward 输出物理速度（Tanh × scale）
  训练时：target = action_norm（归一化），网络输出 raw = Tanh(x)
  loss = MSE(raw, target_norm)，不经过 scale
  推理时：物理速度 = raw × [LINEAR_SCALE, ANGULAR_SCALE]

运行方式：
  python3 train_il.py                          # 默认用 easy+medium
  python3 train_il.py --scenes easy            # 只用 easy
  python3 train_il.py --epochs 100 --lr 3e-4
  python3 train_il.py --eval                   # 训练完自动跑评估
"""

import argparse
import json
import os
import time
from datetime import datetime

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split

# 导入网络定义
import sys
sys.path.append(os.path.dirname(__file__))
from optimus_policy_net import OptimusPolicyNet, OBS_DIM, ACTION_DIM, LINEAR_SCALE, ANGULAR_SCALE

# ==============================================================================
# 配置
# ==============================================================================

DATA_DIR    = os.path.join(os.path.dirname(__file__), '..', 'data')
WEIGHTS_DIR = os.path.join(DATA_DIR, 'il_weights')

# 训练默认参数
DEFAULT_EPOCHS    = 80
DEFAULT_LR        = 3e-4
DEFAULT_BATCH     = 256
DEFAULT_VAL_RATIO = 0.1    # 10% 作为验证集
DEFAULT_PATIENCE  = 15     # early stopping patience

# loss 权重（angular_z 变化范围更大，加权避免被 linear_x 主导）
LOSS_WEIGHT_LINEAR  = 1.0
LOSS_WEIGHT_ANGULAR = 2.0

# scale 向量（用于 target 归一化）
SCALE = torch.tensor([LINEAR_SCALE, ANGULAR_SCALE], dtype=torch.float32)

# ==============================================================================
# Dataset
# ==============================================================================

class ExpertDataset(Dataset):
    """
    从 h5 文件加载专家数据。
    obs:    (N, 88) float32
    action: (N, 2)  float32，归一化值 ∈ [-1, 1]
    target: action / scale，让网络学 Tanh 输出的归一化动作
    """

    def __init__(self, h5_paths: list):
        obs_list, act_list = [], []

        for path in h5_paths:
            if not os.path.exists(path):
                print(f'  ⚠️  文件不存在，跳过: {path}')
                continue
            with h5py.File(path, 'r') as f:
                ep_keys = list(f.keys())
                print(f'  📂 {os.path.basename(path)}: {len(ep_keys)} episodes')
                for k in ep_keys:
                    obs = f[k]['obs'][:]        # (T, 88)
                    act = f[k]['action'][:]     # (T, 2)，归一化值
                    obs_list.append(obs)
                    act_list.append(act)

        assert len(obs_list) > 0, '没有找到任何数据，请检查 h5 文件路径'

        self.obs    = torch.tensor(
            np.concatenate(obs_list, axis=0), dtype=torch.float32)
        action_norm = torch.tensor(
            np.concatenate(act_list, axis=0), dtype=torch.float32)

        # target = 归一化 action 除以 scale → 网络 Tanh 输出的目标
        # 即 target ∈ [-1, 1]，网络直接学 raw Tanh 值
        self.target = action_norm * SCALE.unsqueeze(0)

        print(f'\n  总帧数: {len(self.obs):,}')
        print(f'  obs shape:    {self.obs.shape}')
        print(f'  target shape: {self.target.shape}')
        print(f'  target range: [{self.target.min():.3f}, {self.target.max():.3f}]')

    def __len__(self):
        return len(self.obs)

    def __getitem__(self, idx):
        return self.obs[idx], self.target[idx]


# ==============================================================================
# 加权 MSE Loss
# ==============================================================================

def weighted_mse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    对 linear_x 和 angular_z 分别加权的 MSE loss。
    pred/target shape: (B, 2)
    """
    loss_linear  = F.mse_loss(pred[:, 0], target[:, 0])
    loss_angular = F.mse_loss(pred[:, 1], target[:, 1])
    return LOSS_WEIGHT_LINEAR * loss_linear + LOSS_WEIGHT_ANGULAR * loss_angular


# ==============================================================================
# 训练
# ==============================================================================

def train(args):
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'\n🖥️  设备: {device}')

    # ── 数据加载 ──────────────────────────────────────────────────────────────
    print('\n📂 加载数据...')
    h5_paths = [
        os.path.join(DATA_DIR, f'expert_trajs_{s}.h5')
        for s in args.scenes
    ]
    dataset = ExpertDataset(h5_paths)

    val_size   = max(1, int(len(dataset) * DEFAULT_VAL_RATIO))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        shuffle=True, num_workers=2, pin_memory=(device.type == 'cuda'))
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size,
        shuffle=False, num_workers=2, pin_memory=(device.type == 'cuda'))

    print(f'  训练集: {train_size:,} 帧 | 验证集: {val_size:,} 帧')

    # ── 模型 ──────────────────────────────────────────────────────────────────
    model = OptimusPolicyNet().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f'\n🧠 模型参数量: {total_params:,}')

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)

    # ── 训练循环 ──────────────────────────────────────────────────────────────
    print(f'\n🚀 开始训练 | epochs={args.epochs} lr={args.lr} batch={args.batch_size}')
    print('-' * 60)

    best_val_loss  = float('inf')
    patience_count = 0
    history        = []

    for epoch in range(1, args.epochs + 1):
        # Train
        model.train()
        train_losses = []
        for obs, target in train_loader:
            obs, target = obs.to(device), target.to(device)
            optimizer.zero_grad()
            pred = model(obs)
            loss = weighted_mse_loss(pred, target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for obs, target in val_loader:
                obs, target = obs.to(device), target.to(device)
                pred = model(obs)
                val_losses.append(weighted_mse_loss(pred, target).item())

        train_loss = np.mean(train_losses)
        val_loss   = np.mean(val_losses)
        lr_now     = scheduler.get_last_lr()[0]
        scheduler.step()

        history.append({
            'epoch': epoch, 'train_loss': train_loss,
            'val_loss': val_loss, 'lr': lr_now})

        # 打印进度
        if epoch % 5 == 0 or epoch == 1:
            print(f'Epoch {epoch:3d}/{args.epochs} | '
                  f'train={train_loss:.4f} | val={val_loss:.4f} | '
                  f'lr={lr_now:.2e} | '
                  f'{"✅ best" if val_loss < best_val_loss else ""}')

        # Early stopping + 保存最优
        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            patience_count = 0
            torch.save(model.state_dict(),
                       os.path.join(WEIGHTS_DIR, 'policy_il.pth'))
        else:
            patience_count += 1
            if patience_count >= DEFAULT_PATIENCE:
                print(f'\n⏹️  Early stopping at epoch {epoch} '
                      f'(patience={DEFAULT_PATIENCE})')
                break

    # ── 保存 backbone（RL 初始化用）──────────────────────────────────────────
    # 加载最优权重，只保存 backbone 部分
    model.load_state_dict(
        torch.load(os.path.join(WEIGHTS_DIR, 'policy_il.pth'),
                   map_location=device, weights_only=True))
    torch.save(model.backbone.state_dict(),
               os.path.join(WEIGHTS_DIR, 'backbone_il.pth'))

    # ── 报告 ──────────────────────────────────────────────────────────────────
    report = {
        'timestamp':    datetime.now().isoformat(),
        'scenes':       args.scenes,
        'total_frames': len(dataset),
        'train_frames': train_size,
        'val_frames':   val_size,
        'epochs_run':   len(history),
        'best_val_loss': round(best_val_loss, 6),
        'final_train_loss': round(history[-1]['train_loss'], 6),
        'hyperparams': {
            'lr':         args.lr,
            'batch_size': args.batch_size,
            'epochs':     args.epochs,
            'loss_weights': {
                'linear':  LOSS_WEIGHT_LINEAR,
                'angular': LOSS_WEIGHT_ANGULAR,
            },
        },
        'history': history,
    }

    report_path = os.path.join(WEIGHTS_DIR, 'il_training_report.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)

    print(f'\n{"="*60}')
    print(f'✅ 训练完成')
    print(f'  最优 val loss:  {best_val_loss:.4f}')
    print(f'  训练轮数:       {len(history)}')
    print(f'  policy_il.pth:  {os.path.join(WEIGHTS_DIR, "policy_il.pth")}')
    print(f'  backbone_il.pth:{os.path.join(WEIGHTS_DIR, "backbone_il.pth")}')
    print(f'  报告:           {report_path}')
    print(f'{"="*60}')

    # ── 快速推理验证 ──────────────────────────────────────────────────────────
    print('\n🔍 推理验证（随机 obs）...')
    model.eval()
    with torch.no_grad():
        dummy_obs = torch.randn(4, OBS_DIM).to(device)
        phys = model(dummy_obs)
        print(f'  phys (×scale): linear_x=[{phys[:,0].min():.3f}, {phys[:,0].max():.3f}] m/s  '
              f'angular_z=[{phys[:,1].min():.3f}, {phys[:,1].max():.3f}] rad/s')

    return report


# ==============================================================================
# 主程序
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description='Phase5 Step4 IL训练')
    parser.add_argument('--scenes',      nargs='+',
                        default=['easy', 'medium'],
                        choices=['easy', 'medium'],
                        help='使用哪些场景的数据（默认 easy medium）')
    parser.add_argument('--epochs',      type=int,   default=DEFAULT_EPOCHS)
    parser.add_argument('--lr',          type=float, default=DEFAULT_LR)
    parser.add_argument('--batch-size',  type=int,   default=DEFAULT_BATCH,
                        dest='batch_size')
    args = parser.parse_args()

    print('='*60)
    print('Phase5 Step4 - Imitation Learning 训练')
    print(f'  场景: {args.scenes}')
    print(f'  epochs={args.epochs}  lr={args.lr}  batch={args.batch_size}')
    print('='*60)

    train(args)


if __name__ == '__main__':
    main()
