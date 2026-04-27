#!/usr/bin/env python3
"""
encoder_training.py
职责：训练并对比三种Encoder架构（MLP / GNN / Transformer）

训练目标：
  输入：图数据（节点特征11×8 + 边索引 + 边特征）
  任务：预测当前帧的action（linear_x, angular_z）
  输出：64维感知特征向量（Encoder输出）

三种架构：
  MLP         → 基准线，88维展平输入，无结构假设
  GNN         → 纯PyTorch实现消息传递，理解空间拓扑
  Transformer → 自注意力机制，全局感知11个节点

训练流程：
  顺序独立训练三个模型 → 各自保存权重 → 输出对比报告

数据划分（按时序，不打乱）：
  训练集70% / 验证集20% / 测试集10%

输出文件：
  encoder_mlp.pth
  encoder_gnn.pth
  encoder_transformer.pth
  training_report.json

使用方法：
  python3 encoder_training.py
  python3 encoder_training.py --data action_trace_merged.pt
  python3 encoder_training.py --epochs 100 --batch_size 64
  python3 encoder_training.py --model gnn   # 只训练单个模型
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import json
import argparse
import time
import os
import math
from dataclasses import dataclass, field
from typing import List, Optional

# ── 配置 ────────────────────────────────────────────────────────────────────

DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ENCODER_DIM = 64      # Encoder输出维度
NODE_DIM    = 8       # 节点特征维度
NUM_NODES   = 10      # 固定节点数（base+4links+5obs，goal已移除）
EDGE_DIM    = 3       # 边特征维度（distance, sin_angle, cos_angle）
ACTION_DIM  = 2       # 预测目标（linear_x, angular_z）

# 训练超参数
DEFAULT_EPOCHS     = 80
DEFAULT_BATCH_SIZE = 128
DEFAULT_LR         = 1e-3
WEIGHT_DECAY       = 1e-4
LR_PATIENCE        = 10    # ReduceLROnPlateau patience
EARLY_STOP         = 20    # 早停patience（验证loss不下降）

# 数据划分
TRAIN_RATIO = 0.7
VAL_RATIO   = 0.2
# TEST_RATIO  = 0.1 （剩余部分）

# ── Dataset ──────────────────────────────────────────────────────────────────

class GraphDataset(Dataset):
    """
    从.pt文件加载图数据
    每个样本包含：节点特征、边索引、边特征、action标签
    """
    def __init__(self, frames: list):
        self.frames = frames

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        f = self.frames[idx]

        # 数据已是tensor，直接clone避免共享内存问题
        node_feat = f["node_features"].clone().float()   # (11, 8)
        edge_idx  = f["edge_index"].clone().long()       # (2, E)
        edge_attr = f["edge_attr"].clone().float()       # (E, 3)
        action    = f["action"].clone().float()          # (2,)

        # MLP输入：展平节点特征 (80,)
        mlp_input = node_feat.flatten()

        return {
            "node_feat": node_feat,   # (11, 8)
            "edge_idx":  edge_idx,    # (2, E)
            "edge_attr": edge_attr,   # (E, 3)
            "mlp_input": mlp_input,   # (88,)
            "action":    action       # (2,)
        }


def collate_fn(batch):
    """
    自定义collate：边索引需要offset处理（batch内节点编号偏移）
    节点特征和action正常stack
    """
    node_feats = torch.stack([b["node_feat"] for b in batch])  # (B,11,8)
    mlp_inputs = torch.stack([b["mlp_input"] for b in batch])  # (B,88)
    actions    = torch.stack([b["action"]    for b in batch])  # (B,2)

    # 边索引batch化：每个样本的节点编号加上offset
    edge_idx_list  = []
    edge_attr_list = []
    for i, b in enumerate(batch):
        offset = i * NUM_NODES
        edge_idx_list.append(b["edge_idx"] + offset)
        edge_attr_list.append(b["edge_attr"])

    edge_idx  = torch.cat(edge_idx_list,  dim=1)  # (2, total_edges)
    edge_attr = torch.cat(edge_attr_list, dim=0)  # (total_edges, 3)

    return {
        "node_feat": node_feats,
        "edge_idx":  edge_idx,
        "edge_attr": edge_attr,
        "mlp_input": mlp_inputs,
        "action":    actions,
        "batch_size": len(batch)
    }


# ── 模型定义 ──────────────────────────────────────────────────────────────────

class MLPEncoder(nn.Module):
    """
    基准线：把88维展平特征直接通过MLP映射到64维
    无结构假设，用于对比GNN/Transformer的结构优势
    """
    def __init__(self, input_dim=80, encoder_dim=ENCODER_DIM):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, encoder_dim),
            nn.ReLU()
        )
        self.head = nn.Linear(encoder_dim, ACTION_DIM)

    def encode(self, mlp_input, **kwargs):
        return self.encoder(mlp_input)

    def forward(self, mlp_input, **kwargs):
        z = self.encode(mlp_input)
        return self.head(z)


class GNNLayer(nn.Module):
    """
    单层GNN消息传递（纯PyTorch实现，不依赖torch_geometric）
    消息 = MLP(节点i特征 || 节点j特征 || 边特征)
    聚合 = mean pooling
    更新 = MLP(节点i特征 || 聚合消息)
    """
    def __init__(self, node_dim, edge_dim, out_dim):
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(node_dim * 2 + edge_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU()
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(node_dim + out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU()
        )

    def forward(self, x, edge_idx, edge_attr):
        """
        x:         (B*N, node_dim) 展平的节点特征
        edge_idx:  (2, E) 边索引（已加batch offset）
        edge_attr: (E, edge_dim) 边特征
        """
        src, dst   = edge_idx[0], edge_idx[1]
        total_nodes = x.size(0)

        # 计算消息
        msg = self.msg_mlp(
            torch.cat([x[src], x[dst], edge_attr], dim=-1)
        )  # (E, out_dim)

        # 聚合消息到目标节点（mean pooling）
        agg = torch.zeros(total_nodes, msg.size(-1),
                          device=x.device, dtype=x.dtype)
        count = torch.zeros(total_nodes, 1,
                            device=x.device, dtype=x.dtype)
        agg.scatter_add_(0, dst.unsqueeze(-1).expand_as(msg), msg)
        count.scatter_add_(0, dst.unsqueeze(-1),
                           torch.ones(dst.size(0), 1, device=x.device))
        count = count.clamp(min=1)
        agg   = agg / count

        # 更新节点特征
        x_new = self.update_mlp(torch.cat([x, agg], dim=-1))
        return x_new


class GNNEncoder(nn.Module):
    """
    两层GNN + 全局pooling → 64维Encoder
    理解障碍物之间的空间拓扑关系
    """
    def __init__(self, node_dim=NODE_DIM, edge_dim=EDGE_DIM,
                 hidden_dim=64, encoder_dim=ENCODER_DIM):
        super().__init__()
        # 节点特征投影
        self.node_proj = nn.Linear(node_dim, hidden_dim)

        # 两层GNN
        self.gnn1 = GNNLayer(hidden_dim, edge_dim, hidden_dim)
        self.gnn2 = GNNLayer(hidden_dim, edge_dim, hidden_dim)

        # 全局pooling后的映射
        self.global_mlp = nn.Sequential(
            nn.Linear(hidden_dim, encoder_dim),
            nn.LayerNorm(encoder_dim),
            nn.ReLU()
        )
        self.head = nn.Linear(encoder_dim, ACTION_DIM)

    def encode(self, node_feat, edge_idx, edge_attr, batch_size, **kwargs):
        B = batch_size
        # 展平 (B, 11, 8) → (B*11, 8)
        x = node_feat.view(B * NUM_NODES, -1)
        x = torch.relu(self.node_proj(x))

        # 两层消息传递
        x = self.gnn1(x, edge_idx, edge_attr)
        x = self.gnn2(x, edge_idx, edge_attr)

        # 全局mean pooling：(B*11, hidden) → (B, hidden)
        x = x.view(B, NUM_NODES, -1).mean(dim=1)

        return self.global_mlp(x)  # (B, encoder_dim)

    def forward(self, node_feat, edge_idx, edge_attr, batch_size, **kwargs):
        z = self.encode(node_feat, edge_idx, edge_attr, batch_size)
        return self.head(z)


class TransformerEncoder(nn.Module):
    """
    Transformer自注意力：把11个节点当成序列
    全局感知所有节点关系，不受图结构限制
    CLS token作为全局表示
    """
    def __init__(self, node_dim=NODE_DIM, encoder_dim=ENCODER_DIM,
                 nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        d_model = 64  # Transformer内部维度

        # 节点投影到d_model
        self.input_proj = nn.Linear(node_dim, d_model)

        # CLS token（可学习）
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)

        # 位置编码（简单可学习，11节点+1 CLS）
        self.pos_embed = nn.Parameter(
            torch.zeros(1, NUM_NODES + 1, d_model))
        nn.init.normal_(self.pos_embed, std=0.02)

        # Transformer层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=128, dropout=dropout,
            batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers)

        # 输出映射
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, encoder_dim),
            nn.LayerNorm(encoder_dim),
            nn.ReLU()
        )
        self.head = nn.Linear(encoder_dim, ACTION_DIM)

    def encode(self, node_feat, **kwargs):
        B = node_feat.size(0)

        # 投影节点特征 (B, 11, d_model)
        x = self.input_proj(node_feat)

        # 拼接CLS token (B, 12, d_model)
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1)

        # 加位置编码
        x = x + self.pos_embed

        # Transformer
        x = self.transformer(x)  # (B, 12, d_model)

        # 取CLS token作为全局表示
        z = self.output_proj(x[:, 0, :])  # (B, encoder_dim)
        return z

    def forward(self, node_feat, **kwargs):
        z = self.encode(node_feat)
        return self.head(z)


# ── 训练逻辑 ──────────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, model_type):
    model.train()
    total_loss = 0.0
    for batch in loader:
        optimizer.zero_grad()
        action_gt = batch["action"].to(DEVICE)

        if model_type == "mlp":
            pred = model(mlp_input=batch["mlp_input"].to(DEVICE))
        elif model_type == "gnn":
            pred = model(
                node_feat  = batch["node_feat"].to(DEVICE),
                edge_idx   = batch["edge_idx"].to(DEVICE),
                edge_attr  = batch["edge_attr"].to(DEVICE),
                batch_size = batch["batch_size"]
            )
        else:  # transformer
            pred = model(node_feat=batch["node_feat"].to(DEVICE))

        loss = criterion(pred, action_gt)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def eval_epoch(model, loader, criterion, model_type):
    model.eval()
    total_loss = 0.0
    for batch in loader:
        action_gt = batch["action"].to(DEVICE)

        if model_type == "mlp":
            pred = model(mlp_input=batch["mlp_input"].to(DEVICE))
        elif model_type == "gnn":
            pred = model(
                node_feat  = batch["node_feat"].to(DEVICE),
                edge_idx   = batch["edge_idx"].to(DEVICE),
                edge_attr  = batch["edge_attr"].to(DEVICE),
                batch_size = batch["batch_size"]
            )
        else:
            pred = model(node_feat=batch["node_feat"].to(DEVICE))

        total_loss += criterion(pred, action_gt).item()

    return total_loss / len(loader)


def train_model(model, model_type, train_loader, val_loader,
                epochs, lr, save_path):
    """完整训练流程，含早停和学习率衰减"""
    optimizer = optim.AdamW(model.parameters(),
                            lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=LR_PATIENCE, factor=0.5, verbose=False)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_epoch    = 0
    no_improve    = 0
    train_history = []
    val_history   = []

    print(f"\n{'─'*55}")
    print(f"  训练 {model_type.upper():12s} | "
          f"参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"{'─'*55}")

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader,
                                 optimizer, criterion, model_type)
        val_loss   = eval_epoch(model, val_loader,
                                criterion, model_type)
        scheduler.step(val_loss)
        train_history.append(round(train_loss, 6))
        val_history.append(round(val_loss, 6))

        # 打印进度（每10epoch一次）
        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.time() - t0
            lr_now  = optimizer.param_groups[0]["lr"]
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"train:{train_loss:.4f} val:{val_loss:.4f} | "
                  f"lr:{lr_now:.2e} | {elapsed:.0f}s")

        # 保存最优模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch    = epoch
            no_improve    = 0
            torch.save(model.state_dict(), save_path)
        else:
            no_improve += 1

        # 早停
        if no_improve >= EARLY_STOP:
            print(f"  ⏹  早停于epoch {epoch} "
                  f"（最优epoch {best_epoch} val:{best_val_loss:.4f}）")
            break

    elapsed = time.time() - t0
    print(f"  ✅ 训练完成 | 最优val loss:{best_val_loss:.4f} "
          f"@ epoch {best_epoch} | 耗时:{elapsed:.0f}s")

    return {
        "best_val_loss": round(best_val_loss, 6),
        "best_epoch":    best_epoch,
        "train_history": train_history,
        "val_history":   val_history,
        "elapsed_sec":   round(elapsed, 1)
    }


@torch.no_grad()
def test_model(model, model_type, test_loader, criterion):
    """在测试集上评估，返回loss和action误差统计"""
    model.load_state_dict(torch.load(
        f"encoder_{model_type}.pth", map_location=DEVICE,
        weights_only=True))
    model.eval()

    test_loss  = 0.0
    lin_errors = []
    ang_errors = []

    for batch in test_loader:
        action_gt = batch["action"].to(DEVICE)

        if model_type == "mlp":
            pred = model(mlp_input=batch["mlp_input"].to(DEVICE))
        elif model_type == "gnn":
            pred = model(
                node_feat  = batch["node_feat"].to(DEVICE),
                edge_idx   = batch["edge_idx"].to(DEVICE),
                edge_attr  = batch["edge_attr"].to(DEVICE),
                batch_size = batch["batch_size"]
            )
        else:
            pred = model(node_feat=batch["node_feat"].to(DEVICE))

        test_loss += criterion(pred, action_gt).item()
        err        = (pred - action_gt).abs().cpu()
        lin_errors.append(err[:, 0])
        ang_errors.append(err[:, 1])

    lin_err = torch.cat(lin_errors).mean().item()
    ang_err = torch.cat(ang_errors).mean().item()
    loss    = test_loss / len(test_loader)

    print(f"  📊 测试结果 | loss:{loss:.4f} | "
          f"linear误差:{lin_err:.4f} angular误差:{ang_err:.4f}")

    return {
        "test_loss":    round(loss, 6),
        "linear_mae":   round(lin_err, 4),
        "angular_mae":  round(ang_err, 4)
    }


# ── 主程序 ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",       default="action_trace_merged.pt")
    parser.add_argument("--epochs",     type=int,   default=DEFAULT_EPOCHS)
    parser.add_argument("--batch_size", type=int,   default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr",         type=float, default=DEFAULT_LR)
    parser.add_argument("--model",      default="all",
                        choices=["all", "mlp", "gnn", "transformer"])
    args = parser.parse_args()

    # 加载数据
    print(f"\n📂 加载数据: {args.data}")
    raw = torch.load(args.data, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "frames" in raw:
        frames = raw["frames"]
    elif isinstance(raw, list):
        frames = raw
    else:
        # graph_constructor保存格式
        frames = raw if isinstance(raw, list) else raw.get("frames", raw)

    # 尝试直接读取pt文件中的数据列表
    if not isinstance(frames, list):
        print("⚠️  数据格式不标准，尝试直接使用...")
        frames = raw

    total = len(frames)
    print(f"✅ 共 {total} 帧 | 设备: {DEVICE}")

    # 按时序划分（不打乱，保留时序关系）
    n_train = int(total * TRAIN_RATIO)
    n_val   = int(total * VAL_RATIO)
    train_frames = frames[:n_train]
    val_frames   = frames[n_train:n_train + n_val]
    test_frames  = frames[n_train + n_val:]
    print(f"   训练:{len(train_frames)} 验证:{len(val_frames)} "
          f"测试:{len(test_frames)}")

    train_ds = GraphDataset(train_frames)
    val_ds   = GraphDataset(val_frames)
    test_ds  = GraphDataset(test_frames)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  collate_fn=collate_fn,
                              num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, collate_fn=collate_fn,
                              num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size,
                              shuffle=False, collate_fn=collate_fn,
                              num_workers=0)

    criterion = nn.MSELoss()
    models_to_train = (["mlp", "gnn", "transformer"]
                       if args.model == "all" else [args.model])

    all_results = {}

    for model_type in models_to_train:
        if model_type == "mlp":
            model = MLPEncoder().to(DEVICE)
        elif model_type == "gnn":
            model = GNNEncoder().to(DEVICE)
        else:
            model = TransformerEncoder().to(DEVICE)

        save_path = f"encoder_{model_type}.pth"

        # 训练
        train_result = train_model(
            model, model_type, train_loader, val_loader,
            args.epochs, args.lr, save_path)

        # 测试
        test_result = test_model(model, model_type,
                                 test_loader, criterion)

        all_results[model_type] = {**train_result, **test_result}

    # 输出对比报告
    print(f"\n{'='*55}")
    print(f"  📋 最终对比报告")
    print(f"{'='*55}")
    print(f"  {'模型':14s} {'测试loss':>10s} "
          f"{'linear误差':>12s} {'angular误差':>12s} {'耗时':>8s}")
    print(f"  {'─'*54}")
    for mt, r in all_results.items():
        print(f"  {mt.upper():14s} {r['test_loss']:>10.4f} "
              f"{r['linear_mae']:>12.4f} {r['angular_mae']:>12.4f} "
              f"{r['elapsed_sec']:>7.0f}s")

    # 推荐最优
    if len(all_results) > 1:
        best = min(all_results, key=lambda k: all_results[k]["test_loss"])
        print(f"\n  🏆 推荐架构: {best.upper()} "
              f"(test_loss={all_results[best]['test_loss']:.4f})")
        print(f"     Phase5请使用: encoder_{best}.pth")

    # 保存报告
    report = {
        "data_file":   args.data,
        "total_frames": total,
        "epochs":      args.epochs,
        "batch_size":  args.batch_size,
        "lr":          args.lr,
        "device":      str(DEVICE),
        "results":     all_results
    }
    with open("training_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n💾 报告已保存: training_report.json")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
