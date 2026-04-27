#!/usr/bin/env python3
"""
world_model_dataset.py
======================
从 ppo_trace.h5 构造 World Model 训练数据集。

数据契约（来自 gazebo_env.py _flush_episode）：
  ep_key/obs      : (T, 88) float32  ← obs_t
  ep_key/action   : (T, 2)  float32  ← action_t
  ep_key/next_obs : (T, 88) float32  ← obs_{t+1}，终止帧为全零
  ep_key/done     : (T,)    bool     ← 终止帧标记
  ep_key attrs    : success, collision, terminal

输入 X = [obs_t(88), action_t(2)]  → 90维
输出 Y = next_obs_{t+1}[64:69]     → depth_sectors 5维

过滤规则：
  1. done[t] == True  → 终止帧，next_obs 是全零占位，跳过
  2. depth_sectors 含 NaN 或全零 → 跳过（传感器异常帧）

obs 字段索引（来自 gazebo_env.py _build_obs）：
  [0:64]  gnn_features
  [64:69] depth_sectors  ← World Model 预测目标
  [69:72] goal_relative
  [72:75] robot_state
  [75:79] tactile_embedding
  [79:88] vla_intent (全零)
"""

import glob
import os
from typing import List, Optional

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

# obs 中 depth_sectors 的切片
DEPTH_SLICE = slice(64, 69)
OBS_DIM     = 88
ACTION_DIM  = 2
DEPTH_DIM   = 5


class WorldModelDataset(Dataset):
    """
    参数
    ----
    h5_paths   : 一个或多个 ppo_trace.h5 文件路径（支持多 batch 合并）
    split      : 'train' | 'val'
    val_ratio  : validation 占比（默认 0.15）
    seed       : train/val 划分随机种子
    """

    def __init__(
        self,
        h5_paths: List[str],
        split: str = 'train',
        val_ratio: float = 0.15,
        seed: int = 42,
    ):
        assert split in ('train', 'val')
        self.pairs: List[tuple] = []   # (x: np.ndarray, y: np.ndarray)

        raw = self._load_all(h5_paths)

        # 划分 train/val（按 pair 数量，非 episode 数量）
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(raw))
        cut = int(len(raw) * (1.0 - val_ratio))
        chosen = idx[:cut] if split == 'train' else idx[cut:]

        self.pairs = [raw[i] for i in chosen]

    # ------------------------------------------------------------------
    def _load_all(self, h5_paths: List[str]) -> List[tuple]:
        raw = []
        total_eps   = 0
        skipped_done = 0
        skipped_bad  = 0

        for path in h5_paths:
            if not os.path.exists(path):
                print(f'⚠️  文件不存在，跳过: {path}')
                continue

            with h5py.File(path, 'r') as f:
                for ep_key in f.keys():
                    grp = f[ep_key]
                    obs_arr      = grp['obs'][:]       # (T, 88)
                    action_arr   = grp['action'][:]    # (T, 2)
                    next_obs_arr = grp['next_obs'][:]  # (T, 88)
                    done_arr     = grp['done'][:]      # (T,)  bool

                    total_eps += 1
                    T = len(obs_arr)

                    for t in range(T):
                        # 规则1：终止帧，next_obs 是全零占位，跳过
                        if done_arr[t]:
                            skipped_done += 1
                            continue

                        depth_next = next_obs_arr[t, DEPTH_SLICE]  # (5,)

                        # 规则2：depth 含 NaN 或全零（传感器异常），跳过
                        if np.any(np.isnan(depth_next)) or np.all(depth_next == 0.0):
                            skipped_bad += 1
                            continue

                        x = np.concatenate([obs_arr[t], action_arr[t]]).astype(np.float32)
                        y = depth_next.astype(np.float32)
                        raw.append((x, y))

        print(f'[Dataset] episodes={total_eps} | pairs={len(raw)} | '
              f'skipped_done={skipped_done} | skipped_bad={skipped_bad}')
        return raw

    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        x, y = self.pairs[idx]
        return torch.from_numpy(x), torch.from_numpy(y)


def find_h5_files(data_root: str) -> List[str]:
    """
    自动扫描 data_root 下所有 batch*/ppo_trace.h5 文件。
    例如：data/batch001/ppo_trace.h5 ...
    """
    pattern = os.path.join(data_root, 'batch*', 'ppo_trace.h5')
    paths   = sorted(glob.glob(pattern))
    if not paths:
        # 兜底：直接找 data_root/ppo_trace.h5
        single = os.path.join(data_root, 'ppo_trace.h5')
        if os.path.exists(single):
            paths = [single]
    print(f'[find_h5] 找到 {len(paths)} 个 h5 文件:')
    for p in paths:
        print(f'  {p}')
    return paths
