# Optimus Robotics Stack

**Phase 5 — Obstacle Avoidance via Reinforcement Learning**
**Part 02 — Tactile Bumper, State S Instantiation & Interface Validation**

---

# Part 1 — Implementation

## Objectives

Part 01 established the sensor foundation and defined the 77-dimensional State S structure. Part 02 completes the state pipeline and validates every integration point before RL training begins:

1. **Directional tactile bumper** — four virtual contact sensors fused into a 16-dim embedding
2. **OptimusState.msg finalized** — 88-dimensional observation vector with A/B/C field classification
3. **StateBuilder instantiated** — all perception sources fused and published at 10Hz
4. **GoalManager implemented** — dynamic goal coordinates with xAI interface slot
5. **Interface validation** — xAI goal injection, BCI override, and GRPO trace structure verified by automated test

Completion criteria:

* Tactile embedding stable at zero with no contact; directional response verified for all four faces
* `/optimus_state` publishing at 10Hz with all 88 obs dimensions populated
* `goal_relative` updates correctly when goal is injected via `/interface/xai_goal`
* `bci_active_flag` toggles correctly via `/interface/bci_signal`
* `action_trace.json` `reflection_slot` structure validated by `interface_test.py`
* All three interface tests: PASS

---

## Tactile Bumper Architecture

### Design Decision: Independent Links, Not Chassis Sensors

Four bumper collision bodies are implemented as separate SDF links with fixed joints to chassis. Each independent link produces a unique topic path in the Ignition world tree, making the bridge configuration straightforward and each direction independently addressable.

Ignition Gazebo forces the full topic path regardless of the `<topic>` tag in SDF:

```
/world/diff_drive/model/vehicle_blue/link/bumper_front/sensor/tactile_front/contact
```

The `<topic>` tag is respected by camera and LiDAR sensors but silently ignored by contact sensors. Bridge configuration must use the full path.

### Geometry

Bumper poses are defined in the `vehicle_blue` coordinate frame.

| Bumper | Pose (vehicle_blue frame) | Collision Size |
|--------|--------------------------|----------------|
| Front  | X = 0.9, Y = 0, Z = 0.175 | 0.05 × 1.0 × 0.56 |
| Rear   | X = −1.2, Y = 0, Z = 0.175 | 0.05 × 1.0 × 0.56 |
| Left   | X = −0.151427, Y = 0.96, Z = 0.175 | 2.01142 × 0.05 × 0.56 |
| Right  | X = −0.151427, Y = −0.96, Z = 0.175 | 2.01142 × 0.05 × 0.56 |

Left and right bumper X offset (−0.151427) matches the chassis link origin offset, centering the side bumpers along the full vehicle length. Y = ±0.96 places them outside the wheel outer edge to avoid false positives at rest.

### Signal Processing

`tactile_processor.py` implements a 3-frame sliding window per direction. A direction is declared Hit only when all three consecutive frames report contact. This eliminates single-frame physics engine noise without introducing meaningful latency at 10Hz.

```
window = deque([False, False, False], maxlen=3)
hit = all(window)   # True only on sustained contact
```

Contact timeout: if no message arrives for 0.5 seconds, the window is force-reset to all-False. This handles the case where sustained contact freezes the window in the Hit state after the obstacle is removed.

Output: `Float32MultiArray` on `/perception/tactile_embedding`, 16 dimensions. Indices 0–3 are active (front, rear, left, right). Indices 4–15 are zero-padded, reserved for Neuralink interface.

### Bridge Configuration

Contact sensor topics require `ros_gz_interfaces/msg/Contacts`, not `std_msgs`. Bridge is launched inside `tactile_processor.py` via `subprocess.Popen` to avoid manual startup:

```
ros_gz_interfaces/msg/Contacts[ignition.msgs.Contacts
```

The `Lazy 0` flag in the bridge log indicates the bridge activates only when a ROS2 subscriber is present. `tactile_processor.py` subscribes on startup, which triggers activation.

---

## OptimusState.msg — Final Structure

### Field Classification

Three field classes enforce the data constitution from Phase 1:

| Class | Rule | Fields |
|-------|------|--------|
| A — Observation | Only class visible to RL policy | gnn_features, depth_sectors, goal_relative, robot_state, tactile_embedding, vla_intent |
| B — Target | Supervision only, never enters RL obs | depth_prediction_target, intrinsic_reward |
| C — Meta | Logging, protocol, interface slots | sim_source_flag, xai_*, bci_*, current_goal, goal_updated, yolo_raw_detections, instruction_embedding, meta_instruction_slot |

### PPO Observation Vector (88 dimensions)

```
[0:64]   gnn_features        GNN encoder latent vector
[64:69]  depth_sectors       5-sector LiDAR distances ∈ [0,1]
[69:72]  goal_relative       [dist/50, sin(angle), cos(angle)]
[72:75]  robot_state         [linear_v, heading, angular_v]
[75:79]  tactile_embedding   [front, rear, left, right] (indices 0–3 only)
[79:88]  vla_intent          9-cell spatial occupancy grid
```

Obs dimension increased from 77 (Part 01 definition) to 88. Added fields: `goal_relative` expanded from 2D to 3D (added cos term), `robot_state` expanded to include angular velocity, `tactile_embedding` 4 active dims, `vla_intent` 9 dims.

### Key Design Decisions

**goal_relative normalization: fixed 50.0**
Dynamic normalization was evaluated and rejected. Fixed physical scale ensures PPO learns a stable velocity-to-distance mapping across episodes of varying length. Values above 1.0 (target beyond 50m) are permitted and informative.

**tactile_embedding: store 16, use 4**
The msg stores 16 dimensions for future Neuralink compatibility. PPO reads only indices 0–3. The state_builder slices at assembly time.

**instruction_embedding and instruction_id retained as zero placeholders**
Both fields are frozen at zero for Phase 5. Removing them would require msg file changes when xAI integration begins. Zero-padding costs 512 bytes per frame, acceptable against the total trace file size.

---

## StateBuilder

`state_builder_v4.py` fuses all perception sources into `OptimusState` at 10Hz.

### GNN Inference (Internal)

The GNN encoder runs inside StateBuilder rather than as a separate node. If separated, the 64-dim latent vector and the LiDAR depth sectors inside the same obs vector would describe different moments in time — GNN features computed from the previous YOLO detection frame, depth sectors from the current LiDAR frame. Internal inference ensures the entire obs vector is temporally consistent.

```python
encoder = GNNEncoder()
encoder.load_state_dict(torch.load('encoder_gnn_v2.pth'))
encoder.eval()
# Per frame:
z = encoder.encode(node_feat, edge_idx, edge_attr, batch_size=1)  # R^64
```

Inference runs on CPU to avoid GPU memory competition with future PPO training.

### GoalManager

`goal_manager.py` manages the current target coordinates and computes the robot-frame relative vector. Goal coordinates are in world frame (matching Gazebo odometry origin). The odometry topic /model/vehicle_blue/odometry publishes world-frame position directly. GoalManager uses these coordinates without any transform correction — goal coordinates and robot position are in the same frame by definition.

```python
goal_relative = [distance / 50.0, sin(relative_angle), cos(relative_angle)]
```

External update interface pre-wired for xAI:

```python
goal_manager.update(x, y)   # called via /interface/xai_goal topic
```

### Sensor Buffer and VLA Timeout

All sensor data is held in a buffer dict. The 10Hz publish timer reads from the buffer regardless of whether new sensor data arrived. VLA runs at 1–2Hz; the buffer preserves the last valid grid until a 3-second timeout forces reset to all-zeros.

---

## Interface Validation

`interface_test.py` runs three automated tests against the live system.

### Test 1 — xAI Goal Injection

Publishes `[20.0, 10.0]` to `/interface/xai_goal`. Verifies `goal_relative[0]` shifts from 0.10 to ~0.45. Verifies `current_goal` updates in OptimusState. Additional test: goal at 60m produces `goal_relative[0] = 1.20`, confirming values above 1.0 are passed through correctly.

**Result: PASS**

### Test 2 — BCI Override

Publishes `[1.0, 0.3, −0.1]` to `/interface/bci_signal`. Verifies `bci_active_flag = True` and `bci_override_signal = [0.3, −0.1]` in OptimusState. Publishes `[0.0, 0.0, 0.0]` and verifies flag returns to False.

Phase 5 scope: field recording only. Actual control handoff from PPO to BCI signal is implemented in the Neuralink project.

**Result: PASS**

### Test 3 — GRPO Trace Structure

Reads `action_trace.json` and validates field presence and dimensions for first and last frames. Checks `reflection_slot` contains `deepseek_score`, `failure_reason`, `reward_patch`, `reflection_status = pending`. Checks obs fields: `gnn_features` (64), `depth_sectors` (5), `goal_relative` (3), `vla_intent` (9).

**Result: PASS**

---

## Repository Structure (Phase 5 Part 02)

```
05_RL/
└── 05_RL_02_state_interface/
    ├── scripts/
    │   ├── optimus_controls/
    │   │   └── tactile_processor.py      # Contact sensor bridge + 3-frame filter + 16-dim embedding [NEW]
    │   ├── optimus_interfaces/
    │   │   ├── state_builder_v4.py       # 10Hz fusion node — GNN inference + all sensors [NEW]
    │   │   ├── goal_manager.py           # Dynamic goal coordinates, xAI update interface [NEW]
    │   │   └── trace_recorder_v2.py      # Aligned to new OptimusState, action_trace.json [NEW]
    │   ├── optimus_interfaces/msg
    │   │   └── OptimusState.msg          # Finalized — 88-dim obs, A/B/C field classification [NEW]
    │   ├── tests/
    │   │   └── interface_test.py         # Automated interface validation — 3 tests, all PASS [NEW]
    │   └── optimus_world.sdf             # Updated: 4 bumper links + contact system plugin
    └── README.md
```

---

## Explicit Exclusions (Phase 5 Part 02)

* No RL training
* No reward function
* No policy network
* No IL data collection
* No PPO environment (Gym interface reserved for Part 03+)

State S instantiated. Interface slots validated. Data pipeline complete.
Foundation ready for Part 03: Expert data collection (IL).

---
