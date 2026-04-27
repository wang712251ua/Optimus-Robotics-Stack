# Optimus Robotics Stack

**Phase 3 — Policy Learning (GNN Encoder + Imitation Learning)**

---

# Part 1 — Phase 3 Implementation

## Objectives

Phase 3 establishes:

1. **Structured scene representation via Graph Neural Network (GNN)**
2. **Multi-architecture Encoder comparison (MLP / GNN / Transformer)**
3. **Imitation learning from human teleoperation data**
4. **Full data pipeline from raw perception to training-ready graph tensors**
5. **Encoder evaluation framework for Phase 5 RL integration**

Completion criteria:

* Graph constructor converts OptimusState frames to `(node, edge_index, edge_attr)` tensors
* GNN Encoder trained and validated on 4,710 cleaned frames
* All three architectures benchmarked on identical test split
* Best encoder weights saved and ready for Phase 5 policy network input
* Data pipeline fully documented and reproducible

---

## Architectural Principle

Phase 3 introduces structured spatial reasoning while preserving the perception–decision separation defined in Phases 1 and 2.

Key invariant:

> Perception produces observations.
> Encoder compresses observations into latent vectors.
> Policy (Phase 5) maps latent vectors to actions.
> Encoder and policy are strictly separated modules.

---

## Graph Representation Design

### Node Structure (11 nodes fixed)

| Index | Type        | Description                        |
|-------|-------------|------------------------------------|
| 0     | base (0.00) | Robot center of mass               |
| 1–4   | link (0.33) | Four chassis corners               |
| 5–9   | obs (0.67)  | Up to 5 obstacles, sorted by distance |
| 10    | goal (1.00) | Target waypoint                    |

Node feature vector (dim=8):

```
[type, dx, dy, dz, vx, vy, radius, conf]
```

Normalization:
* dx, dy normalized by 10m
* dz normalized by 2m
* vx, vy normalized by 5 m/s
* radius, conf in [0, 1]

Empty obstacle slots are zero-padded.

---

### Edge Structure

Edge features (dim=3):

```
[distance, sin(angle), cos(angle)]
```

Edge connections:
* `base ↔ obs` (bidirectional) for all active obstacles
* `base ↔ goal` (bidirectional)
* `obs ↔ obs` edges disabled in Phase 3 (reserved for Phase 5)

---

## Data Pipeline

```
Gazebo Simulation
  └─ gz_yolo_perception_node_v2.py  → /perception/yolo_3d_obstacles
  └─ vla_grid_node_gz.py            → /perception/vla_grid_occupancy

StateBuilder_v3.py
  └─ subscribes all perception topics
  └─ publishes /optimus_state (OptimusState msg)

trace_recorder.py
  └─ subscribes /optimus_state + /cmd_vel
  └─ writes action_trace_round*.json

merge_and_clean.py
  └─ reads all round files
  └─ applies 3-stage cleaning
  └─ writes action_trace_merged.json

graph_constructor.py
  └─ reads action_trace_merged.json
  └─ builds graph tensors per frame
  └─ writes action_trace_merged.pt

encoder_training.py
  └─ reads action_trace_merged.pt
  └─ trains MLP / GNN / Transformer
  └─ writes encoder_*.pth + training_report.json
```

---

## Data Collection

### Simulation Environment

* Simulator: Gazebo (Ignition) with `diff_drive` world
* Robot: `vehicle_blue` differential drive platform
* Obstacle types: SUV (radius 1.0m), Pickup Truck (radius 1.2m), Fire Hydrant (radius 0.25m)
* Obstacle layouts: random / slalom / lshape
* Speed profiles: slow (1) / medium (2) / fast (3)

### Collection Protocol

| Round | Mode    | Speed  | Raw Frames |
|-------|---------|--------|------------|
| 1     | random  | slow   | 2,475      |
| 2     | random  | medium | 1,078      |
| 3     | random  | fast   | 802        |
| 4     | slalom  | slow   | 1,403      |
| 5     | slalom  | medium | 1,252      |
| 6     | slalom  | fast   | 986        |
| 7     | lshape  | slow   | 618        |
| 8     | lshape  | medium | 529        |
| 9     | lshape  | fast   | 556        |
| **Total** |     |        | **9,699**  |

---

## Data Cleaning

Three-stage cleaning pipeline (`merge_and_clean.py`):

| Stage | Rule | Frames Removed |
|-------|------|----------------|
| Basic filter | No perception AND no action | 0 |
| Audit filter | Consecutive audit_slot=-1.0 > 20 frames | 222 |
| Repeat filter | Same action repeated > 50 frames (keep head/tail 5) | 967 |
| **After cleaning** | | **8,535** |

Graph constructor further filters frames with no active obstacles:

* Final training frames: **4,710**
* Non-zero action ratio: **94.7%**

Action distribution:

| Type       | Frames | Ratio |
|------------|--------|-------|
| Straight   | 6,200  | 73%   |
| Combined   | 1,812  | 21%   |
| Turn only  | 523    | 6%    |
| Static     | 0      | 0%    |

---

## Encoder Architecture Comparison

Three architectures trained on identical data splits (70% train / 20% val / 10% test):

| Model       | Params  | Test Loss | Linear MAE | Angular MAE | Time | Epoch       |
|-------------|---------|-----------|------------|-------------|------|-------------|
| MLP         | 64,834  | 0.0271    | 0.1298     | 0.0924      | 14s  |      80     |
| **GNN**     | **38,914** | **0.0229** | **0.1231** | **0.0869** | **20s** |      80     |
| **GNN**     | **38,914** | **0.0232** | **0.1209** | **0.0809** | **41s** |      174    |
| Transformer | 72,770  | 0.0268    | 0.1304     | 0.0933      | 24s  |      80     |

**Selected architecture: GNN**

Reasons:
* Lowest test loss with fewest parameters
* Graph structure explicitly encodes spatial topology
* Message passing propagates obstacle proximity signals naturally
* 15% lower loss than MLP using 40% fewer parameters

---

## Repository Structure (Phase 3)

```
03_policy_learning/
├── scripts/
│   ├── optimus_controls/
│   │   ├── gz_yolo_perception_node_v2.py   # Gazebo YOLO 3D perception
│   │   ├── teleop_bridge.cpp               # Gazebo Motion control
│   │   └── vla_grid_node_gz.py             # Gazebo VLA semantic grid
│   ├── optimus_interfaces/
│   │   ├── msg/
│   │   │   └── OptimusState.msg            # Added obstacle_3d_data, timestamp
│   │   ├── StateBuilder_v3.py              # Gazebo state aggregator
│   │   └── trace_recorder.py               # Action trace recorder (updated)
│   ├── optimus_world.sdf                   # Gazebo map
│   ├── random_spawn_v3.py                  # Obstacle layout generator
│   ├── merge_and_clean.py                  # Data cleaning and merging
│   ├── graph_constructor.py                # Graph tensor builder
│   └── encoder_training.py                 # MLP / GNN / Transformer training
├── data/
│   ├── action_trace_round*.json            # Raw collection (9 rounds)
│   ├── action_trace_merged.json            # Cleaned and merged
│   └── action_trace_merged.pt              # Graph tensors (4,710 frames)
├── weights/
│   ├── encoder_gnn.pth                     # Selected encoder (Phase 5 input)
│   ├── encoder_mlp.pth                     # Baseline
│   └── encoder_transformer.pth             # Alternative
├── reports/
│   └── training_report.json                # Full benchmark results
└── README.md

experimental/
├── 03_policy_learning/
│   ├── spawn_obstacles.sh                # Obstacle layout generator
│   └── gz_yolo_perception_node.py        # Gazebo YOLO 3D perception
```

---

## Explicit Exclusions (Phase 3)

* No RL training
* No reward shaping
* No online policy execution
* No dynamic obstacles
* No obs-to-obs edges (reserved for Phase 5)

Encoder is trained. Policy is not yet active.

---

## Phase 4 / Phase 5 Interface

The GNN Encoder output:

```
Input:  graph (node_features: 11×8, edge_index: 2×E, edge_attr: E×3)
Output: latent vector z ∈ R^64
```

Phase 5 RL policy network receives `z` as state input.
Encoder weights are frozen during Phase 5 RL training (default).
Fine-tuning encoder jointly with policy is reserved for Phase 6.

---

# Part 2 — Internal Q&A (Private)

**Q1: Why GNN instead of a larger MLP?**
GNN explicitly encodes spatial topology through message passing. The edge index tells the model which nodes are connected, so it learns obstacle proximity directly. MLP treats all 88 features as a flat vector with no structural priors. GNN achieves lower loss with 40% fewer parameters because the inductive bias matches the problem structure.

**Q2: Why fix 11 nodes instead of variable-length input?**
Fixed graph size allows batching without padding masks. Empty obstacle slots are zero-padded, which the model learns to ignore through low confidence scores. Variable-length would require graph-level padding or pointer networks, adding unnecessary complexity at this stage.

**Q3: Why is the Transformer weaker than GNN here?**
Transformers require large datasets to learn spatial attention patterns from scratch. With 4,710 frames, the Transformer overfits to dominant straight-driving patterns. GNN's message passing provides a stronger inductive bias for spatial reasoning with limited data.

**Q4: Why is turn-only at only 6%?**
Manual teleoperation naturally produces more straight-line driving. Turns are brief and occur only when approaching obstacles. This imbalance limits the encoder's angular prediction accuracy. Addressed in Phase 5 through RL exploration which generates more diverse trajectories.

**Q5: Why not train directly on the 8,535 cleaned frames?**
Graph constructor requires at least one active obstacle node to build a meaningful graph. Frames with no YOLO detections produce degenerate graphs with only base, links, and goal nodes. These frames carry no spatial reasoning signal and were filtered.

**Q6: Why record audit_slot in trace data?**
Audit slot captures semantic-geometric consistency between YOLO and VLA. Frames with persistent mismatch (audit=-1.0 for 20+ consecutive frames) indicate degraded perception quality. Filtering these prevents the encoder from learning from unreliable perceptual states.

**Q7: Can the encoder be used without Gazebo in Phase 5?**
Yes. The encoder takes a fixed-format graph tensor as input. As long as the perception pipeline produces the correct node and edge format, the encoder is environment-agnostic. Phase 5 can run in Gazebo, CARLA, or a real robot with the same encoder weights.

**Q8: Why shuffle data before training?**
The 9 collection rounds each have distinct obstacle layouts and driving styles. Without shuffling, train/val/test splits would concentrate specific patterns in each set. Shuffling ensures each split contains samples from all rounds and speeds.

---

# Part 3 — Technical Log (Private)

### Core Insight: Scripts Are Individually Correct But Collectively Broken

The most important lesson from Phase 3:

Each script generated by AI was individually correct. The YOLO node published valid detections. The StateBuilder aggregated topics correctly. The trace recorder saved valid JSON. The graph constructor built valid tensors.

**But they did not form a coherent module.**

Data format mismatches accumulated silently:
* YOLO published `[count, dx, dy, dz, conf, radius, ...]` (stride=5)
* StateBuilder expected `[count, dx, dy, dz, conf, ...]` (stride=4)
* Graph constructor assumed `(dx, dy, dz)` were normalized
* Trace recorder saved raw sensor values without normalization flags

The system ran without errors but produced meaningless training data.

### The Fix: Think Backwards

The solution was to reason from output to input:

```
What does encoder_training.py need?
  → node_features tensor with specific normalization

What does graph_constructor.py need to produce that?
  → obstacle_3d in world-relative meters with known scale

What does trace_recorder.py need to record for that?
  → raw dx/dy/dz in meters, not normalized

What does StateBuilder_v3.py need to publish for that?
  → obstacle_3d_data field in OptimusState with stride=5

What does gz_yolo_perception_node_v2.py need to produce for that?
  → /perception/yolo_3d_obstacles with matching stride
```

Only after tracing this chain end-to-end did the pipeline become coherent.

### Specific Data Conflicts Resolved

1. **Stride mismatch**: YOLO node stride=5, StateBuilder expected stride=4. Fixed by aligning both to `[count, dx, dy, dz, conf, radius, ...]`.

2. **Coordinate system**: YOLO outputs camera-relative coordinates. Graph constructor assumed robot-relative. Fixed by confirming YOLO 3D projection gives robot-frame dx/dy/dz directly.

3. **Normalization timing**: Early versions normalized in StateBuilder. Graph constructor then normalized again. Fixed by normalizing only inside graph_constructor.

4. **Action format**: trace_recorder saved `{"linear_x": ..., "angular_z": ...}` as dict. graph_constructor saved as `tensor([lx, az])`. encoder_training expected dict keys. Fixed by standardizing to tensor format throughout.

5. **Audit slot field name**: StateBuilder used `audit_slot`, trace_recorder looked for `meta.audit_slot`. Field path mismatch silently set all audit values to 0.0. Fixed by aligning field access paths.

### Obstacle Model Selection

Tested 6 Fuel models for YOLO recognition:

| Model | Recognition | Distance | Decision |
|-------|-------------|----------|----------|
| SUV | ✅ reliable | >8m | kept |
| Pickup Truck | ✅ reliable | >8m | kept |
| Fire Hydrant | ✅ reliable | >6m | kept |
| Sedan | ❌ not recognized | — | removed |
| Construction Cone | ❌ low conf | <3m only | removed |
| Motorcycle | ❌ model missing | — | removed |

Final pool: SUV + Truck + Fire Hydrant (3 classes, 3 size tiers).

White ground plane improved SUV recognition significantly (dark model vs light background contrast).

### Teleoperation Quality

Remote DCV latency introduced ~200–400ms control delay. This affected:
* Turn frame ratio (6% of dataset)
* Aggressive avoidance maneuvers difficult to execute
* Fast speed rounds produced fewer frames per session

Mitigation: collected 9 rounds across all modes/speeds. Merged dataset provides sufficient diversity despite per-round quality variance.

### Training Observations

* All three models still improving at epoch 80 — no early stopping triggered
* Extended GNN training to 200 epochs: early stop at epoch 154 (val: 0.0231)
* 200-epoch result did not significantly surpass 80-epoch result
* Conclusion: data bottleneck, not training budget bottleneck
* Turn-frame underrepresentation (6%) is the ceiling on angular MAE improvement

### What Phase 3 Taught About AI-Assisted Development

1. **AI generates correct scripts, not correct systems.** Each script was valid in isolation. Integration required explicit human reasoning about data contracts between modules.

2. **Backward design is essential.** Starting from the training objective and tracing data requirements backward through each stage was the only reliable approach.

3. **Silent failures are the hardest bugs.** Format mismatches did not cause crashes. They produced plausible-looking data that trained a model learning nothing meaningful.

4. **Test at every interface boundary.** Adding print statements at each topic boundary (published format vs. expected format) caught mismatches before they propagated.

5. **Version control each script independently.** Changing StateBuilder to fix a stride issue broke trace_recorder's field assumptions. Changes must be traced through all downstream consumers.

---

## Architectural Milestone

Phase 3 completes:

**Structured Spatial Encoding via Graph Neural Network**

System now supports:

* 3D obstacle perception from Gazebo RGBD camera
* Fixed-topology graph representation of robot scene
* Trained GNN Encoder producing 64-dimensional latent vectors
* Encoder evaluation framework across three architectures
* Phase 5 RL integration interface defined

Encoder weights are frozen and ready for policy learning.
