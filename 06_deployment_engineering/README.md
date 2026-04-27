# Optimus Robotics Stack

**Phase 6 — Deployment Engineering**  

---

# Part 1 — Implementation 

## What This Part Does

Phase 05 produced a PPO corridor navigation policy achieving 87.5% success rate (batch006), along with trajectory alignment and world model exploration modules. Phase 06 does not extend learning capability. Its sole objective is to harden the trained system into a deployable form: exporting the policy to a framework-independent format, adding a safety monitoring layer, and producing a robustness audit.

Three engineering deliverables are produced: an ONNX-exported policy that removes runtime dependency on the training framework, an SNN-style emergency safety monitor implemented as an independent ROS2 node, and a TRV deployment robustness audit covering task performance, runtime stability, safety validity, and system auditability.

The PPO policy weights from batch006 are frozen throughout. No new training occurs in this phase.

---

## Modules

### 1. ONNX Policy Export

The trained PPO policy (`policy_batch006_final.zip`) is exported to ONNX format, removing the Stable Baselines3 runtime dependency from the inference path.

**Export architecture:**

The policy network processes the 88-dimensional observation vector through the following path:

```
obs (88) → OptimusBackbone (Linear 88→256, LayerNorm, ReLU, Linear 256→128, ReLU)
         → mlp_extractor
         → action_net (Linear 128→64, ReLU, Linear 64→2)
         → clamp([-1, 1])
         → action (2)
```

The GNN encoder that produces `obs[0:64]` runs inside StateBuilder v4 and is not part of the exported network. The ONNX model receives the fully assembled 88-dimensional observation as input.

**Export validation:**

| Check | Result |
|-------|--------|
| PolicyWrapper vs SB3 `predict()` | Max error: `0.00e+00` |
| ONNX vs PyTorch | Max error: `5.96e-07` |
| Model size | 0.25 MB |
| Input | `obs (1, 88) float32` |
| Output | `action (1, 2) float32`, range `[-1, 1]` |

A key implementation detail: the PPO `action_net` does not apply Tanh internally — it outputs raw logits. SB3 applies `clamp([-1, 1])` at the predict boundary, not `tanh`. The `PolicyWrapper` must replicate this with `torch.clamp` rather than `torch.tanh`; using `tanh` produces a maximum error of 0.147, which is unacceptable for deployment.

**Runtime scaling:**

The ONNX output is in `[-1, 1]`. Velocity scaling is applied after inference:
```
linear_x  = action[0] * 0.5   # MAX_LINEAR_VEL = 0.5 m/s
angular_z = action[1] * 1.0   # MAX_ANGULAR_VEL = 1.0 rad/s
```

**ONNX evaluation:**

A parallel evaluation script (`test_policy_onnx.py`) replicates the existing `test_policy.py` evaluation path, replacing SB3 inference with ONNX Runtime. The script is invoked through `rl_master.py` using `--eval-onnx-model`, preserving the existing node startup sequence, topic handshake, and odometry reset procedures that were established during Phase 5.

Approximately four episodes were run under Level 99 corridor conditions with `goal = far`. Observed success rate was approximately 50%, consistent with the difficulty of the `far` configuration and the small sample size. Behavioral patterns — obstacle avoidance trajectory, steering response, approach angle — were qualitatively identical to the original SB3 policy.

---

### 2. SNN Emergency Safety Monitor

A Leaky Integrate-and-Fire (LIF) safety monitor implemented as an independent ROS2 node. The node subscribes to `/optimus_state` and publishes an emergency flag to `/safety/emergency_stop`.

**Design principle:**

The SNN monitor is a safety fuse, not a controller. It does not participate in navigation decisions. A simple threshold check (`if min_depth < X: stop`) is sensitive to sensor noise — a single spurious reading triggers a false alarm. The LIF mechanism instead accumulates evidence over time: repeated low-level danger signals build up membrane potential until the threshold is crossed.

**LIF update rule:**

```
membrane_t = decay × membrane_{t-1} + risk_t

if membrane_t ≥ threshold:
    spike → emergency_stop = True
    membrane_t = reset_value
```

**Risk signal composition:**

```
risk = 0.7 × lidar_risk + 1.2 × tactile_risk + speed_risk

lidar_risk  = max(0, (warn_dist_norm - min_sector) / warn_dist_norm)
              depth_sectors normalized: sector_norm = distance_m / 10.0
tactile_risk = 1.0 if max(tactile_embedding[:4]) > 0.5 else 0.0
speed_risk   = 0.5 if (linear_v > 0.15 and lidar_risk > 0.3) else 0.0
```

Tactile risk carries the highest weight (1.2) because physical contact has already occurred. Speed-close risk applies an additional penalty when the robot is moving quickly toward a nearby obstacle.

**Parameters and validation:**

Two parameter sets were tested:

| Parameter Set | `threshold` | `warn_dist_norm` | Purpose |
|---------------|-------------|------------------|---------|
| Default | 1.0 | 0.20 (≈2m) | False positive control |
| Demo-sensitive | 0.8 | 0.30 (≈3m) | Trigger path verification |

Under default parameters during normal navigation, `snn_risk` remained near zero (range: `2e-05` to `~0.85`). No false positives were observed. Under demo-sensitive parameters, the monitor accumulated repeated low-level risk signals (single-frame risk: 0.13–0.16) and triggered emergency spikes, confirming the LIF accumulation mechanism functions correctly.

Two topics are published: `/safety/emergency_stop` (Bool) carries the binary decision signal for other nodes; `/safety/snn_risk` (Float32) exposes the current membrane value for real-time observation. The membrane value resets to 0.2 after each spike — not to zero — so that sustained danger produces faster subsequent spikes.

**Active stop mode:**

An `--active-stop` flag causes the node to publish zero `/cmd_vel` on emergency. This mode is implemented but not used in evaluation: simultaneous publication by the policy and the SNN node creates a last-writer-wins conflict on `/cmd_vel` with no guaranteed priority ordering. Resolution requires a command arbitration layer, which is identified as future work.

---

### 3. TRV Deployment Robustness Audit

A deployment robustness audit covering four dimensions: Task performance, Runtime stability, Safety validity, and System auditability.

Full report: `evals/trv_report.md`

**Summary:**

| Dimension | Result |
|-----------|--------|
| T — Task Performance | ONNX policy completes episodes; behavior consistent with PPO |
| R — Runtime Stability | Pipeline stable; ONNX export numerically verified |
| V — Safety Validity | No false positives (default params); trigger path verified (demo params) |
| S — System Auditability | Outcomes logged; frames saved; scripts reproducible |

**Known limitations:**
- ONNX evaluation sample size is small (n ≈ 4); a statistically rigorous benchmark requires 20+ episodes per condition
- Active stop arbitration is unresolved
- VLA was used during imitation learning but removed from PPO training due to high inference cost; it serves as a technical validation only, with the intent vector set to all-zeros in deployment
- All evaluation is in Gazebo simulation; real hardware not tested

---

## Repository Structure

```

06_deployment_engineering/
├── scripts/
│   ├── export_onnx.py              # ONNX export + validation script
│   ├── test_policy_onnx.py         # ONNX evaluation (mirrors test_policy.py)
│   ├── snn_emergency_node.py       # LIF safety monitor ROS2 node
│   └── rl_master.py                # update
├── deployment/
│   └── policy.onnx                 # Exported ONNX policy (0.25 MB)
├── evals/
│   └── trv_report.md              # TRV deployment robustness audit
└── README.md

experimental/
├── 06_deployment_engineering/
│   └── policy_inference_node.py    # Decoupled inference node (design reference)

```

**Note on `policy_inference_node.py`:**  
This script implements a fully decoupled ROS2 inference node that subscribes to `/optimus_state` and publishes to `/cmd_vel` without depending on `GazeboEnv` or any training framework component. It is retained as a design reference and architectural demonstration. It is not used in evaluation because the existing `rl_master.py` + `test_policy_onnx.py` path already handles topic handshake, odometry reset, and node lifecycle management that were established and debugged over Phase 5. Replacing a stable orchestration layer with a new one at the end of the project introduces unnecessary risk.

---

## System Components Overview

| Component | Role | Implementation |
|-----------|------|----------------|
| Perception | Multi-modal state construction | YOLOv8 + LiDAR + tactile + GNN (obs=88) |
| Control Policy | Navigation decision making | PPO policy, ONNX-exported for deployment |
| Safety Monitor | Emergency stop detection | SNN/LIF independent ROS2 node |
| Evaluation Pipeline | ONNX runtime validation | `test_policy_onnx.py` via `rl_master.py` |
| VLA Interface | Reserved, all-zeros in deployment | Technical validation only |

---

