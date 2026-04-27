#!/usr/bin/env python3
"""
world_model_rssm.py
===================
额外A：工业级 RSSM World Model（DreamerV3 简化版）

架构五块（工业核心，缺一不可）：
  Encoder   : obs(88) → z_obs(32)
  GRU       : (h_{t-1}, z_{t-1}, a_{t-1}) → h_t      ← 确定性时序记忆
  Prior     : p(z_t | h_t)                             ← 只看历史，纯"脑补"
  Posterior : q(z_t | h_t, z_obs_t)                   ← 看到真实obs后修正
  Decoder   : [h_t, z_t] → depth(5)                   ← 重建预测目标

因果结构保证：
  Prior 的输入 = h_t（GRU输出），不含当前obs
  h_t 由 (h_{t-1}, z_{t-1}, a_{t-1}) 更新，也不含当前obs
  → Prior 只能用历史信息"想象"，符合world model因果要求

Loss（三项）：
  L = MSE(pred_depth, gt_depth)        ← Reconstruction
    + max(KL(posterior||prior), free_bits)  ← KL下限约束，防posterior collapse
  free_bits = 1.0 nats（DreamerV3工业设计）

Phase 5 宪法约束：
  - 完全独立训练，不接触PPO
  - 不进入控制闭环
  - 产出：对比报告 + 架构理解

用法：
  python world_model_rssm.py --data-root ../data/corridor/
  python world_model_rssm.py --data-root ../data/corridor/ --seq-len 16 --batch-size 32
"""

import argparse
import glob
import json
import os
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ==============================================================================
# 超参数默认值
# ==============================================================================
OBS_DIM      = 88
ACTION_DIM   = 2
DEPTH_SLICE  = slice(64, 69)
DEPTH_DIM    = 5

Z_OBS_DIM    = 32    # Encoder输出维度
H_DIM        = 128   # GRU隐状态维度
Z_DIM        = 32    # latent z维度（Prior/Posterior输出）

FREE_BITS    = 1.0   # KL下限（nats），防posterior collapse
KL_BETA      = 1.0   # KL权重

SEQ_LEN      = 16    # 序列截断长度（BPTT）
BATCH_SIZE   = 64
LR           = 3e-4
EPOCHS       = 60
PATIENCE     = 10
VAL_RATIO    = 0.15


# ==============================================================================
# 数据集：序列采样（和MLP版本的本质区别）
# ==============================================================================

class RSSMDataset(Dataset):
    """
    从h5文件里截取长度为seq_len的连续序列片段。
    不跨episode边界截断。

    返回：
      obs_seq    : (seq_len, 88)
      action_seq : (seq_len, 2)
      depth_seq  : (seq_len, 5)  ← 每步的depth_sectors作为重建目标
    """

    def __init__(self, h5_paths, seq_len=SEQ_LEN, split='train',
                 val_ratio=VAL_RATIO, seed=42):
        self.seq_len = seq_len
        self.segments = []   # (obs片段, action片段, depth片段)

        raw = []
        for path in h5_paths:
            if not os.path.exists(path):
                continue
            with h5py.File(path, 'r') as f:
                for ep_key in f.keys():
                    obs    = f[ep_key]['obs'][:]       # (T, 88)
                    action = f[ep_key]['action'][:]    # (T, 2)
                    done   = f[ep_key]['done'][:]      # (T,)

                    # 找到episode内的有效连续区间（不跨done边界）
                    T = len(obs)
                    start = 0
                    for t in range(T):
                        if done[t] or t == T - 1:
                            end = t  # 不含终止帧
                            seg_len = end - start
                            if seg_len >= seq_len:
                                # 从这段里尽量多截片段（步长=seq_len//2，重叠采样）
                                step = max(1, seq_len // 2)
                                for s in range(start, end - seq_len + 1, step):
                                    o = obs[s:s+seq_len].astype(np.float32)
                                    a = action[s:s+seq_len].astype(np.float32)
                                    d = obs[s:s+seq_len, DEPTH_SLICE].astype(np.float32)
                                    raw.append((o, a, d))
                            start = t + 1

        # train/val划分
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(raw))
        cut = int(len(raw) * (1.0 - val_ratio))
        chosen = idx[:cut] if split == 'train' else idx[cut:]
        self.segments = [raw[i] for i in chosen]

        print(f'[RSSMDataset/{split}] segments={len(self.segments)} '
              f'(seq_len={seq_len})')

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        o, a, d = self.segments[idx]
        return (torch.from_numpy(o),
                torch.from_numpy(a),
                torch.from_numpy(d))


# ==============================================================================
# 模型五块
# ==============================================================================

class Encoder(nn.Module):
    """obs(88) → z_obs(32)：感知压缩"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(OBS_DIM, 128), nn.ReLU(),
            nn.Linear(128, 64),      nn.ReLU(),
            nn.Linear(64, Z_OBS_DIM),
        )

    def forward(self, obs):
        return self.net(obs)


class GRUTransition(nn.Module):
    """
    确定性时序记忆：(h_{t-1}, z_{t-1}, a_{t-1}) → h_t
    输入不含当前obs，保证因果结构。
    """
    def __init__(self):
        super().__init__()
        self.gru = nn.GRUCell(
            input_size  = Z_DIM + ACTION_DIM,
            hidden_size = H_DIM,
        )

    def forward(self, h_prev, z_prev, action):
        """
        h_prev : (B, H_DIM)
        z_prev : (B, Z_DIM)
        action : (B, 2)
        → h_t  : (B, H_DIM)
        """
        inp = torch.cat([z_prev, action], dim=-1)
        return self.gru(inp, h_prev)


class Prior(nn.Module):
    """
    p(z_t | h_t)：只用历史信息"脑补"当前latent。
    输入 = h_t（GRU输出），不含当前obs。
    这是world model做imagination的核心。
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(H_DIM, 64), nn.ReLU(),
        )
        self.mu_head    = nn.Linear(64, Z_DIM)
        self.logvar_head = nn.Linear(64, Z_DIM)

    def forward(self, h):
        feat   = self.net(h)
        mu     = self.mu_head(feat)
        logvar = self.logvar_head(feat).clamp(-4, 4)
        return mu, logvar


class Posterior(nn.Module):
    """
    q(z_t | h_t, z_obs_t)：看到真实obs后修正latent。
    输入 = [h_t, z_obs_t] 拼接，显式体现信息校正。
    训练时用Posterior采样z；推理(imagination)时用Prior。
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(H_DIM + Z_OBS_DIM, 64), nn.ReLU(),
        )
        self.mu_head     = nn.Linear(64, Z_DIM)
        self.logvar_head = nn.Linear(64, Z_DIM)

    def forward(self, h, z_obs):
        feat   = self.net(torch.cat([h, z_obs], dim=-1))
        mu     = self.mu_head(feat)
        logvar = self.logvar_head(feat).clamp(-4, 4)
        return mu, logvar


class Decoder(nn.Module):
    """
    [h_t, z_t] → depth(5)：确定性记忆+随机latent共同参与重建。
    Sigmoid输出，对应depth归一化到[0,1]。
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(H_DIM + Z_DIM, 64), nn.ReLU(),
            nn.Linear(64, 32),            nn.ReLU(),
            nn.Linear(32, DEPTH_DIM),
            nn.Sigmoid(),
        )

    def forward(self, h, z):
        return self.net(torch.cat([h, z], dim=-1))


class RSSM(nn.Module):
    """
    整合五块的RSSM模型。
    forward做训练（用Posterior）；imagine做推理（用Prior）。
    """
    def __init__(self):
        super().__init__()
        self.encoder    = Encoder()
        self.transition = GRUTransition()
        self.prior      = Prior()
        self.posterior  = Posterior()
        self.decoder    = Decoder()

    def forward(self, obs_seq, action_seq):
        """
        训练路径：逐步展开序列，每步用Posterior采样z。

        obs_seq    : (B, T, 88)
        action_seq : (B, T, 2)
        返回：
          pred_depths  : (B, T, 5)   重建的depth
          kl_seq       : (B, T)      每步的KL散度
        """
        B, T, _ = obs_seq.shape
        device   = obs_seq.device

        h = torch.zeros(B, H_DIM, device=device)
        z = torch.zeros(B, Z_DIM, device=device)

        pred_depths = []
        kl_seq      = []

        for t in range(T):
            obs_t    = obs_seq[:, t, :]     # (B, 88)
            action_t = action_seq[:, t, :]  # (B, 2)

            # Step1: GRU更新（输入不含当前obs，保证因果）
            h = self.transition(h, z, action_t)  # (B, H_DIM)

            # Step2: Encoder压缩当前obs
            z_obs = self.encoder(obs_t)           # (B, Z_OBS_DIM)

            # Step3: Prior（只用h，纯历史）
            p_mu, p_logvar = self.prior(h)

            # Step4: Posterior（h + z_obs，信息校正）
            q_mu, q_logvar = self.posterior(h, z_obs)

            # Step5: 从Posterior采样z（训练时）
            z = self._reparameterize(q_mu, q_logvar)  # (B, Z_DIM)

            # Step6: Decoder重建depth
            pred_depth = self.decoder(h, z)             # (B, 5)
            pred_depths.append(pred_depth.unsqueeze(1))

            # Step7: KL散度（Posterior||Prior）
            kl = self._kl_divergence(q_mu, q_logvar, p_mu, p_logvar)
            kl_seq.append(kl.unsqueeze(1))

        pred_depths = torch.cat(pred_depths, dim=1)  # (B, T, 5)
        kl_seq      = torch.cat(kl_seq,      dim=1)  # (B, T)
        return pred_depths, kl_seq

    @torch.no_grad()
    def imagine(self, obs_init, action_seq, n_steps):
        """
        推理路径（imagination）：
        给定初始obs，之后完全用Prior在latent空间自回归，不依赖真实obs。
        这是world model的核心工业价值：无传感器条件下的"想象"。

        obs_init   : (B, 88)   第0步的真实obs（用于初始化latent）
        action_seq : (B, n_steps, 2)
        返回：
          imagined_depths : (B, n_steps, 5)
        """
        B      = obs_init.shape[0]
        device = obs_init.device

        # 初始化：用第0步真实obs
        h = torch.zeros(B, H_DIM, device=device)
        z_obs = self.encoder(obs_init)
        p_mu, p_logvar = self.prior(h)
        q_mu, q_logvar = self.posterior(h, z_obs)
        z = self._reparameterize(q_mu, q_logvar)

        imagined = []
        for t in range(n_steps):
            action_t = action_seq[:, t, :]
            h = self.transition(h, z, action_t)

            # 只用Prior（不依赖obs）← imagination的关键
            p_mu, p_logvar = self.prior(h)
            z = self._reparameterize(p_mu, p_logvar)

            pred_depth = self.decoder(h, z)
            imagined.append(pred_depth.unsqueeze(1))

        return torch.cat(imagined, dim=1)  # (B, n_steps, 5)

    @staticmethod
    def _reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    @staticmethod
    def _kl_divergence(q_mu, q_logvar, p_mu, p_logvar):
        """
        KL(q||p)，analytically。
        返回 (B,)，即每个样本的KL值。
        """
        p_var = torch.exp(p_logvar)
        q_var = torch.exp(q_logvar)
        kl = 0.5 * (
            p_logvar - q_logvar
            + (q_var + (q_mu - p_mu).pow(2)) / p_var
            - 1
        )
        return kl.sum(dim=-1)  # sum over z_dim → (B,)


# ==============================================================================
# 训练
# ==============================================================================

def compute_loss(pred_depths, depth_seq, kl_seq, free_bits, kl_beta):
    """
    L = MSE(pred, gt) + beta * max(KL, free_bits)

    free_bits是KL下限约束（不是权重调整）：
    当KL < free_bits时不施加梯度，防止模型把KL优化到0
    导致prior==posterior（latent失去意义）。
    """
    recon_loss = F.mse_loss(pred_depths, depth_seq)
    # free_bits约束：KL低于下限时不惩罚
    kl_clamped = torch.clamp(kl_seq, min=free_bits)
    kl_loss    = kl_clamped.mean()
    total      = recon_loss + kl_beta * kl_loss
    return total, recon_loss.item(), kl_loss.item()


def train(args):
    # ── 数据 ─────────────────────────────────────────────────────────────────
    h5_paths = sorted(glob.glob(
        os.path.join(args.data_root, 'batch*', 'ppo_trace.h5')))
    if not h5_paths:
        raise FileNotFoundError(f'找不到h5文件: {args.data_root}')

    train_ds = RSSMDataset(h5_paths, seq_len=args.seq_len, split='train')
    val_ds   = RSSMDataset(h5_paths, seq_len=args.seq_len, split='val')

    if len(train_ds) == 0:
        raise RuntimeError('训练集为空，seq_len可能太长，尝试--seq-len 8')

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=2, pin_memory=True)

    print(f'[RSSM] train={len(train_ds)} val={len(val_ds)} segments')

    # ── 模型 ─────────────────────────────────────────────────────────────────
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model  = RSSM().to(device)
    opt    = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched  = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode='min', factor=0.5, patience=5)

    n_params = sum(p.numel() for p in model.parameters())
    print(f'[RSSM] device={device} | params={n_params:,}')

    # VRAM记录
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()

    # ── 训练循环 ─────────────────────────────────────────────────────────────
    best_val = float('inf')
    patience_cnt = 0
    history = {'train_loss': [], 'val_loss': [],
               'train_recon': [], 'train_kl': []}
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        # Train
        model.train()
        t_losses, t_recons, t_kls = [], [], []
        for obs_seq, act_seq, dep_seq in train_loader:
            obs_seq = obs_seq.to(device)
            act_seq = act_seq.to(device)
            dep_seq = dep_seq.to(device)

            pred_depths, kl_seq = model(obs_seq, act_seq)
            loss, recon, kl = compute_loss(
                pred_depths, dep_seq, kl_seq, FREE_BITS, args.kl_beta)
            # kl_beta_annealed = min(args.kl_beta, (epoch / 20.0) * args.kl_beta)
            # loss, recon, kl = compute_loss(
            #     pred_depths, dep_seq, kl_seq, FREE_BITS, kl_beta_annealed)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
            opt.step()

            t_losses.append(loss.item())
            t_recons.append(recon)
            t_kls.append(kl)

        # Val
        model.eval()
        v_losses = []
        with torch.no_grad():
            for obs_seq, act_seq, dep_seq in val_loader:
                obs_seq = obs_seq.to(device)
                act_seq = act_seq.to(device)
                dep_seq = dep_seq.to(device)
                pred_depths, kl_seq = model(obs_seq, act_seq)
                loss, _, _ = compute_loss(
                    # pred_depths, dep_seq, kl_seq, FREE_BITS, kl_beta_annealed)
                    pred_depths, dep_seq, kl_seq, FREE_BITS, args.kl_beta)
                v_losses.append(loss.item())

        train_loss = np.mean(t_losses)
        val_loss   = np.mean(v_losses)
        history['train_loss'].append(round(train_loss, 6))
        history['val_loss'].append(round(val_loss, 6))
        history['train_recon'].append(round(np.mean(t_recons), 6))
        history['train_kl'].append(round(np.mean(t_kls), 6))

        sched.step(val_loss)

        if epoch % 5 == 0 or epoch == 1:
            elapsed = time.time() - t_start
            print(f'  epoch={epoch:04d} | loss={train_loss:.5f} '
                  f'(recon={np.mean(t_recons):.5f} kl={np.mean(t_kls):.3f}) '
                  f'| val={val_loss:.5f} | {elapsed:.1f}s')

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            patience_cnt = 0
            torch.save(model.state_dict(), args.output_model)
            print(f'  ✅ 新最优 val={best_val:.5f}')
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f'  ⏹  Early stopping at epoch {epoch}')
                break

    # ── 评估：imagination rollout（Prior自回归，不依赖obs）──────────────────
    print('[Eval] 计算imagination rollout误差 (Prior-only, 无传感器)...')
    model.load_state_dict(torch.load(args.output_model, map_location=device))
    model.eval()

    rollout_errors = {1: [], 3: [], 5: []}
    mlp_baseline = {1: 0.00265, 3: 0.00404, 5: 0.00579}  # MLP版本结果

    with torch.no_grad():
        for obs_seq, act_seq, dep_seq in val_loader:
            obs_seq = obs_seq.to(device)
            act_seq = act_seq.to(device)
            dep_seq = dep_seq.to(device)
            B = obs_seq.shape[0]

            for k in [1, 3, 5]:
                if obs_seq.shape[1] < k:
                    continue
                imagined = model.imagine(
                    obs_seq[:, 0, :],
                    act_seq[:, :k, :],
                    n_steps=k,
                )  # (B, k, 5)
                # 和第k步的真实depth比较
                gt_k  = dep_seq[:, k-1, :]          # (B, 5)
                pred_k = imagined[:, -1, :]           # (B, 5)
                mse = F.mse_loss(pred_k, gt_k).item()
                rollout_errors[k].append(mse)

    # VRAM
    vram_mb = 0
    if device == 'cuda':
        vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024

    # ── 报告 ─────────────────────────────────────────────────────────────────
    rollout_rssm = {
        '1_step': round(float(np.mean(rollout_errors[1])), 6),
        '3_step': round(float(np.mean(rollout_errors[3])), 6),
        '5_step': round(float(np.mean(rollout_errors[5])), 6),
    }

    report = {
        'model': 'RSSM (DreamerV3-style, simplified)',
        'architecture': {
            'encoder':    f'MLP obs(88)→z_obs({Z_OBS_DIM})',
            'gru':        f'GRUCell input=(z+a)={Z_DIM+ACTION_DIM}, hidden={H_DIM}',
            'prior':      f'MLP h({H_DIM})→(mu,logvar)({Z_DIM}) — history only',
            'posterior':  f'MLP [h,z_obs]({H_DIM+Z_OBS_DIM})→(mu,logvar)({Z_DIM})',
            'decoder':    f'MLP [h,z]({H_DIM+Z_DIM})→depth({DEPTH_DIM})',
            'total_params': n_params,
        },
        'training': {
            'seq_len':    args.seq_len,
            'batch_size': args.batch_size,
            'epochs_trained': len(history['train_loss']),
            'best_val_loss':  round(best_val, 6),
            'free_bits':  FREE_BITS,
            'kl_beta':    args.kl_beta,
        },
        'rollout_mse': {
            'method': (
                'Prior-only imagination: after obs_0 initialization, '
                'subsequent steps use only Prior (no real obs). '
                'This is the key industrial value: world simulation without sensors.'
            ),
            'rssm': rollout_rssm,
            'mlp_baseline': mlp_baseline,
            'comparison': {
                '1_step_delta': round(rollout_rssm['1_step'] - mlp_baseline[1], 6),
                '3_step_delta': round(rollout_rssm['3_step'] - mlp_baseline[3], 6),
                '5_step_delta': round(rollout_rssm['5_step'] - mlp_baseline[5], 6),
            },
        },
        'resource': {
            'peak_vram_mb': round(vram_mb, 1),
            'mlp_vram_mb':  'not recorded (minimal)',
            'note': 'RSSM requires sequence batching; VRAM scales with seq_len',
        },
        'analysis': {
            'kl_final_train': history['train_kl'][-1] if history['train_kl'] else None,
            'kl_health': (
                'KL > free_bits indicates posterior successfully differs from prior '
                '(latent is meaningful). KL ≈ free_bits indicates potential collapse.'
            ),
            'expected_finding': (
                'RSSM 1-step reconstruction may be worse than MLP due to KL regularization overhead. '
                'Multi-step imagination (Prior rollout) demonstrates the key architectural advantage: '
                'physically plausible depth prediction without sensor input. '
                'On low-dimensional tasks with limited data (~62k frames), '
                'MLP is sufficient; RSSM advantage emerges in complex visual/long-horizon tasks.'
            ),
        },
        'training_history': history,
    }

    with open(args.output_report, 'w') as f:
        json.dump(report, f, indent=2)

    # ── 打印 ─────────────────────────────────────────────────────────────────
    print(f'\n[完成]')
    print(f'  RSSM rollout (imagination, Prior-only):')
    print(f'    1-step: {rollout_rssm["1_step"]:.5f}  '
          f'(MLP: {mlp_baseline[1]:.5f}, delta={rollout_rssm["1_step"]-mlp_baseline[1]:+.5f})')
    print(f'    3-step: {rollout_rssm["3_step"]:.5f}  '
          f'(MLP: {mlp_baseline[3]:.5f}, delta={rollout_rssm["3_step"]-mlp_baseline[3]:+.5f})')
    print(f'    5-step: {rollout_rssm["5_step"]:.5f}  '
          f'(MLP: {mlp_baseline[5]:.5f}, delta={rollout_rssm["5_step"]-mlp_baseline[5]:+.5f})')
    print(f'  Peak VRAM: {vram_mb:.0f} MB')
    print(f'  Final KL:  {history["train_kl"][-1] if history["train_kl"] else "N/A"}')
    print(f'  报告: {args.output_report}')


# ==============================================================================
# CLI
# ==============================================================================

def parse_args():
    p = argparse.ArgumentParser(description='RSSM World Model (DreamerV3-style)')
    p.add_argument('--data-root',     type=str,   default='../data/corridor')
    p.add_argument('--seq-len',       type=int,   default=SEQ_LEN)
    p.add_argument('--batch-size',    type=int,   default=BATCH_SIZE)
    p.add_argument('--lr',            type=float, default=LR)
    p.add_argument('--epochs',        type=int,   default=EPOCHS)
    p.add_argument('--kl-beta',       type=float, default=KL_BETA)
    p.add_argument('--output-model',  type=str,   default='world_model_rssm.pth')
    p.add_argument('--output-report', type=str,   default='world_model_rssm_report.json')
    return p.parse_args()


if __name__ == '__main__':
    train(parse_args())
