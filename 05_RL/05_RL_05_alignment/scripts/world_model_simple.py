#!/usr/bin/env python3
"""
world_model_simple.py
=====================
One-step depth 预测模型。

架构：MLP 3层，90 → 128 → 64 → 5
输入：[obs_t(88), action_t(2)]  = 90 维
输出：depth_sectors_{t+1}       = 5 维（已归一化 [0,1]）

设计原则（来自 Phase 5 宪法）：
  - 独立训练，独立 optimizer
  - 严禁梯度传回 PPO
  - 预测结果不进入 RL observation 或 reward
  - 存在目的：物理常识展示 + Phase 6 报告
"""

import torch
import torch.nn as nn

INPUT_DIM  = 90   # obs(88) + action(2)
OUTPUT_DIM = 5    # depth_sectors
HIDDEN_1   = 128
HIDDEN_2   = 64


class WorldModelSimple(nn.Module):
    """
    轻量 MLP，one-step depth predictor。

    输出层用 Sigmoid（depth 已归一化到 [0,1]）。
    若你的 depth 归一化范围不是严格 [0,1]，
    可把 Sigmoid 换成 ReLU，在 train 脚本里不做额外 clamp 即可。
    """

    def __init__(
        self,
        input_dim:  int = INPUT_DIM,
        output_dim: int = OUTPUT_DIM,
        hidden_1:   int = HIDDEN_1,
        hidden_2:   int = HIDDEN_2,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_1),
            nn.ReLU(),
            nn.Linear(hidden_1, hidden_2),
            nn.ReLU(),
            nn.Linear(hidden_2, output_dim),
            nn.Sigmoid(),   # 输出压到 [0,1]，与 depth 归一化对齐
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, 90)  float32
        返回: (B, 5)  float32
        """
        return self.net(x)

    def predict_np(self, obs: "np.ndarray", action: "np.ndarray") -> "np.ndarray":
        """
        便捷推理接口（numpy in / numpy out），用于 eval 脚本。
        obs    : (88,) float32
        action : (2,)  float32
        返回   : (5,)  float32
        """
        import numpy as np
        x = torch.from_numpy(
            np.concatenate([obs, action]).astype("float32")
        ).unsqueeze(0)
        with torch.no_grad():
            return self.net(x).squeeze(0).numpy()
