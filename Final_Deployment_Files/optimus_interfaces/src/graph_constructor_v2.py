import json
import numpy as np
import os
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

# ==============================================================================
# graph_constructor.py
# 职责：读取 action_trace.json，构造供 GNN/Transformer/MLP 三种模型共用的图数据
#
# N=11 固定节点协议：
#   Node 0:    robot_base  (type=0)
#   Node 1-4:  robot_links (type=1) × 4
#   Node 5-9:  obstacles   (type=2) × 5
#   [goal节点已移除，Phase5用GoalManager动态管理]
#
# 节点特征 (10, 8)：
#   [type, dx, dy, dz, vx, vy, radius, conf]
#
# 边（最多6条，无 obs↔obs）：
#   robot_base → obstacle_i  （仅conf>0的有效障碍物）
#   robot_base → goal
#
# 边特征 (E, 3)：
#   [distance, sin(angle), cos(angle)]
#
# 归一化（唯一定义点，所有模型共用）：
#   dx,dy,dz / 10.0   type,vx,vy / 5.0   radius / 1.0   conf不变
#
# 三种模型输出格式：
#   GNN:         node_features(11,8), edge_index(2,E), edge_attr(E,3)
#   Transformer: sequence(11,8)  ← 直接用node_features，无需额外处理
#   MLP:         flat(88,)       ← node_features.flatten()
# ==============================================================================

# ── 归一化常数（唯一定义点）────────────────────────────────────────────────────
NORM = {
    'dx':     10.0,
    'dy':     10.0,   # 对称归一化，覆盖±10米
    'dz':     2.0,
    'vx':     5.0,
    'vy':     5.0,
    'radius': 1.0,
    'conf':   1.0     # 已0~1，不需要归一化
}

# ── 节点类型常数────────────────────────────────────────────────────────────────
TYPE_BASE     = 0
TYPE_LINK     = 1
TYPE_OBSTACLE = 2
TYPE_GOAL     = 3

# ── 固定配置────────────────────────────────────────────────────────────────────
ROBOT_LINKS = [
    [ 0.85,  0.50, 0.20],   # 右前角
    [ 0.85, -0.50, 0.20],   # 左前角
    [-1.15,  0.50, 0.20],   # 右后角
    [-1.15, -0.50, 0.20],   # 左后角
]
ROBOT_LINK_RADIUS = 0.55    # 覆盖车宽方向的安全半径
GOAL_POS          = [5.0, 0.0, 0.0]  # 默认目标点
GOAL_RADIUS       = 0.5
ENABLE_OBS_OBS_EDGES = False  # Phase3关闭，Phase5实验时改True


@dataclass
class GraphData:
    """
    单帧图数据，三种模型共用同一数据结构
    GNN:         node_features, edge_index, edge_attr
    Transformer: node_features（直接作为sequence）
    MLP:         node_features.flatten()
    """
    # 帧元信息
    session_id: str
    frame_id:   int
    timestamp:  float

    # 核心图数据
    node_features: np.ndarray  # (11, 8) float32
    edge_index:    np.ndarray  # (2, E)  int64
    edge_attr:     np.ndarray  # (E, 3)  float32

    # 标签（供监督训练用）
    action:           dict      # {"linear_x": float, "angular_z": float}
    intrinsic_reward: float

    # 原始元数据（供调试和DeepSeek审计）
    vla_grid:     List[int]
    audit_slot_0: float
    sim_source:   bool

    # 三种模型的预计算格式（懒加载）
    _flat: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def for_gnn(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """GNN输入：(node_features, edge_index, edge_attr)"""
        return self.node_features, self.edge_index, self.edge_attr

    @property
    def for_transformer(self) -> np.ndarray:
        """Transformer输入：(11, 8) sequence，直接用node_features"""
        return self.node_features

    @property
    def for_mlp(self) -> np.ndarray:
        """MLP输入：(88,) 展平向量"""
        if self._flat is None:
            self._flat = self.node_features.flatten()
        return self._flat


def _normalize(value: float, key: str) -> float:
    """单值归一化，clamp到[-1, 1]"""
    normalized = value / NORM[key]
    return float(np.clip(normalized, -1.0, 1.0))


def _build_node_features(obs: dict) -> np.ndarray:
    """
    构造 (11, 8) 节点特征矩阵
    格式：[type, dx, dy, dz, vx, vy, radius, conf]
    所有值已归一化
    """
    nodes = np.zeros((10, 8), dtype=np.float32)
    vx = obs.get("velocity", 0.0)
    vy = 0.0  # 差分驱动小车，侧向速度为0

    # Node 0：robot_base
    # dx/dy/dz = 0（坐标原点），速度来自里程计
    nodes[0] = [
        TYPE_BASE / 3.0,          # type归一化到0~1
        0.0,                       # dx=0（原点）
        0.0,                       # dy=0
        0.0,                       # dz=0
        _normalize(vx, 'vx'),      # 前向速度
        _normalize(vy, 'vy'),      # 侧向速度（通常0）
        _normalize(ROBOT_LINK_RADIUS, 'radius'),
        1.0                        # conf=1（确定存在）
    ]

    # Node 1-4：robot_links（车体四个角点）
    for i, link in enumerate(ROBOT_LINKS):
        nodes[1 + i] = [
            TYPE_LINK / 3.0,
            _normalize(link[0], 'dx'),
            _normalize(link[1], 'dy'),
            _normalize(link[2], 'dz'),
            _normalize(vx, 'vx'),      # 刚体，和base速度相同
            _normalize(vy, 'vy'),
            _normalize(ROBOT_LINK_RADIUS, 'radius'),
            1.0                         # conf=1（确定存在）
        ]

    # Node 5-9：obstacles（最多5个，不足的保持全0）
    obstacles = obs.get("obstacles_3d", [])
    for i in range(5):
        if i < len(obstacles):
            o = obstacles[i]
            nodes[5 + i] = [
                TYPE_OBSTACLE / 3.0,
                _normalize(o["dx"],     'dx'),
                _normalize(o["dy"],     'dy'),
                _normalize(o["dz"],     'dz'),
                0.0,                    # vx=0（静态障碍物）
                0.0,                    # vy=0
                _normalize(o["radius"], 'radius'),
                float(o["conf"])        # conf已0~1
            ]
        # i >= len(obstacles)：保持全0（表示该槽位无障碍物）

    # Node 10：goal
    # nodes[10] = [
    #     TYPE_GOAL / 3.0,
    #     _normalize(GOAL_POS[0], 'dx'),
    #     _normalize(GOAL_POS[1], 'dy'),
    #     _normalize(GOAL_POS[2], 'dz'),
    #     0.0,                    # goal不移动
    #     0.0,
    #     _normalize(GOAL_RADIUS, 'radius'),
    #     1.0                     # conf=1（目标确定存在）
    # ]

    return nodes


def _build_edges(nodes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    构造边
    规则：
      robot_base(0) → 有效obstacle(5-9)  仅conf>0的槽位
      robot_base(0) → goal(10)            始终存在
      obs↔obs：由ENABLE_OBS_OBS_EDGES控制，Phase3关闭

    边特征 (E, 3)：[distance, sin(angle), cos(angle)]
      distance = 两节点欧氏距离（归一化空间）
      angle    = 从base看向目标节点的水平方位角
    """
    edges_src  = []
    edges_dst  = []
    edge_attrs = []

    def compute_edge_attr(src_node, dst_node):
        """计算两节点间的边特征"""
        dx = dst_node[1] - src_node[1]  # 归一化空间的dx差
        dy = dst_node[2] - src_node[2]  # 归一化空间的dy差
        distance = float(np.sqrt(dx**2 + dy**2))
        angle    = float(np.arctan2(dy, dx))
        return [distance, np.sin(angle), np.cos(angle)]

    # robot_base → 有效obstacle
    for i in range(5):
        obs_node = nodes[5 + i]
        if obs_node[7] > 0:  # conf > 0 表示该槽位有效
            edges_src.append(0)
            edges_dst.append(5 + i)
            edge_attrs.append(compute_edge_attr(nodes[0], obs_node))

            # 双向边（消息传递需要双向）
            edges_src.append(5 + i)
            edges_dst.append(0)
            edge_attrs.append(compute_edge_attr(obs_node, nodes[0]))

    # robot_base → goal（始终存在）
    # edges_src.append(0)
    # edges_dst.append(10)
    # edge_attrs.append(compute_edge_attr(nodes[0], nodes[10]))
    # edges_src.append(10)
    # edges_dst.append(0)
    # edge_attrs.append(compute_edge_attr(nodes[10], nodes[0]))

    # obs↔obs（Phase3关闭）
    if ENABLE_OBS_OBS_EDGES:
        valid_obs = [5 + i for i in range(5) if nodes[5 + i][7] > 0]
        for i in range(len(valid_obs)):
            for j in range(i + 1, len(valid_obs)):
                src, dst = valid_obs[i], valid_obs[j]
                edges_src.extend([src, dst])
                edges_dst.extend([dst, src])
                edge_attrs.append(compute_edge_attr(nodes[src], nodes[dst]))
                edge_attrs.append(compute_edge_attr(nodes[dst], nodes[src]))

    if len(edges_src) == 0:
        # 没有任何有效边（极端情况）
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_attr  = np.zeros((0, 3), dtype=np.float32)
    else:
        edge_index = np.array([edges_src, edges_dst], dtype=np.int64)
        edge_attr  = np.array(edge_attrs,              dtype=np.float32)

    return edge_index, edge_attr


def process_frame(frame: dict) -> Optional[GraphData]:
    """
    处理单帧数据，返回GraphData
    返回None表示该帧无效（无障碍物感知数据）
    """
    obs = frame.get("observation", {})

    # 二次过滤：必须有3D障碍物数据才构建图
    # （trace_recorder已过滤，这里作为防御性检查）
    if not obs.get("obstacles_3d"):
        return None

    node_features        = _build_node_features(obs)
    edge_index, edge_attr = _build_edges(node_features)

    return GraphData(
        session_id        = frame.get("session_id", "unknown"),
        frame_id          = frame.get("frame_id",   0),
        timestamp         = frame.get("timestamp",  0.0),
        node_features     = node_features,
        edge_index        = edge_index,
        edge_attr         = edge_attr,
        action            = frame.get("action", {"linear_x": 0.0, "angular_z": 0.0}),
        intrinsic_reward  = frame.get("supervision", {}).get("intrinsic_reward", 0.0),
        vla_grid          = frame.get("meta", {}).get("vla_grid", [0]*9),
        audit_slot_0      = frame.get("meta", {}).get("audit_slot", [0.0])[0],
        sim_source        = frame.get("meta", {}).get("sim_source", True)
    )


def load_dataset(json_path: str) -> List[GraphData]:
    """
    读取action_trace.json，返回GraphData列表
    自动处理新格式（带session根节点）和旧格式（直接列表）
    """
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"找不到数据文件: {json_path}")

    with open(json_path, 'r') as f:
        raw = json.load(f)

    # 兼容两种格式
    if isinstance(raw, dict) and "traces" in raw:
        frames = raw["traces"]          # 新格式（带session根节点）
    elif isinstance(raw, list):
        frames = raw                    # 旧格式（直接列表）
    else:
        raise ValueError("action_trace.json格式不正确")

    dataset   = []
    skipped   = 0
    for frame in frames:
        graph = process_frame(frame)
        if graph is not None:
            dataset.append(graph)
        else:
            skipped += 1

    print(f"✅ 数据加载完成 | 有效帧: {len(dataset)} | 跳过帧: {skipped}")
    return dataset

def save_to_pt(dataset: List[GraphData], output_path: str):
    """
    将GraphData列表保存为PyTorch格式
    encoder_training.py直接torch.load读取
    """
    import torch
    torch_data = [{
        'node_features': torch.tensor(g.node_features, dtype=torch.float32),
        'edge_index':    torch.tensor(g.edge_index,    dtype=torch.long),
        'edge_attr':     torch.tensor(g.edge_attr,     dtype=torch.float32),
        'action':        torch.tensor([g.action['linear_x'],
                                       g.action['angular_z']],
                                      dtype=torch.float32),
        'session_id':    g.session_id,
        'frame_id':      g.frame_id,
        'audit_slot_0':  g.audit_slot_0
    } for g in dataset]
    torch.save(torch_data, output_path)
    print(f'✅ 已保存 {len(torch_data)} 帧到 {output_path}')

def print_graph_summary(graph: GraphData):
    """打印单帧图数据摘要，用于调试"""
    n_edges = graph.edge_index.shape[1]
    n_valid_obs = int(sum(1 for i in range(5)
                          if graph.node_features[5+i][7] > 0))
    print(f"\n{'='*50}")
    print(f"Session: {graph.session_id} | Frame: {graph.frame_id}")
    print(f"Timestamp: {graph.timestamp:.3f}")
    print(f"有效障碍物: {n_valid_obs}/5 | 边数: {n_edges}")
    print(f"Action: linear={graph.action['linear_x']:.3f} "
          f"angular={graph.action['angular_z']:.3f}")
    print(f"Audit slot[0]: {graph.audit_slot_0}")
    print(f"\n节点特征 (10×8):")
    labels = (['base'] + [f'link{i}' for i in range(4)] +
               [f'obs{i}'  for i in range(5)])
    for i, (label, row) in enumerate(zip(labels, graph.node_features)):
        print(f"  {label:6s}: type={row[0]:.2f} dx={row[1]:.3f} "
              f"dy={row[2]:.3f} dz={row[3]:.3f} "
              f"vx={row[4]:.3f} vy={row[5]:.3f} "
              f"r={row[6]:.3f} conf={row[7]:.3f}")
    print(f"\nGNN  输入形状: node{graph.for_gnn[0].shape} "
          f"edge_idx{graph.for_gnn[1].shape} "
          f"edge_attr{graph.for_gnn[2].shape}")
    print(f"Transformer输入形状: {graph.for_transformer.shape}")
    print(f"MLP  输入形状: {graph.for_mlp.shape}")


# ── 主程序（独立运行用于验证数据）────────────────────────────────────────────

if __name__ == '__main__':
    import sys

    json_path = sys.argv[1] if len(sys.argv) > 1 else 'action_trace.json'
    print(f"读取数据文件: {json_path}")

    dataset = load_dataset(json_path)

    if len(dataset) == 0:
        print("❌ 没有有效数据帧")
        sys.exit(1)

    # 打印第一帧摘要
    print_graph_summary(dataset[0])

    # 打印最后一帧摘要
    if len(dataset) > 1:
        print_graph_summary(dataset[-1])

    # 数据集统计
    print(f"\n{'='*50}")
    print(f"数据集统计:")
    print(f"  总帧数:     {len(dataset)}")
    print(f"  节点形状:   {dataset[0].node_features.shape}")
    print(f"  MLP维度:    {dataset[0].for_mlp.shape[0]}")

    edge_counts = [d.edge_index.shape[1] for d in dataset]
    print(f"  平均边数:   {np.mean(edge_counts):.1f}")
    print(f"  最大边数:   {max(edge_counts)}")
    print(f"  最小边数:   {min(edge_counts)}")

    actions = [d.action['linear_x'] for d in dataset]
    print(f"  非零action帧: {sum(1 for a in actions if abs(a) > 0.01)}/{len(dataset)}")
    save_to_pt(dataset, json_path.replace('.json', '.pt'))
