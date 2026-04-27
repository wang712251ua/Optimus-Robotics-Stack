# TRV Deployment Robustness Audit Report
**Project:** AGI全家桶 — Robot Body (L2)  
**Phase:** 6.4  
**Date:** 2026-04  
**Model:** `policy_batch006_final.zip` → `policy.onnx`  
**Evaluation Condition:** Level 99 (Corridor), Goal = far  

---

## Overview

TRV in this project is implemented as a **deployment robustness audit** rather than a statistically exhaustive benchmark. The goal is to verify that the ONNX policy, state pipeline, SNN safety monitor, and logging pipeline remain operational under the final deployment configuration.

Four dimensions are audited:

| Dimension | Description |
|-----------|-------------|
| **T** — Task Performance | Can the ONNX policy complete navigation episodes? |
| **R** — Runtime Stability | Does the pipeline run without crashes or topic failures? |
| **V** — Safety Validity | Does the SNN safety monitor behave correctly? |
| **S** — System Auditability | Are outcomes logged and reviewable? |

---

## T — Task Performance

**Training baseline (PPO, batch006):**  
Success rate: **87.5% (14/16 episodes)**, Level 99 corridor, backbone frozen.  
This is the best-performing checkpoint across all training batches.

**ONNX deployment evaluation:**  
Approximately 4 episodes run under identical conditions (Level 99, goal = far).  
Observed success/failure ratio: approximately 50/50.

**Behavioral observation:**  
ONNX policy behavior is qualitatively similar to the original SB3 PPO policy. Steering and avoidance patterns are consistent. The performance gap between training (87.5%) and deployment evaluation is attributed to:
- Small evaluation sample size (n ≈ 4)
- `goal = far` is the hardest configuration, requiring traversal of all three obstacle groups
- No cherry-picking: all runs included regardless of outcome

**Conclusion:** ONNX policy successfully runs complete episodes and produces navigation behavior consistent with the trained PPO policy. ✅

---

## R — Runtime Stability

**ONNX export validation:**

| Check | Result |
|-------|--------|
| PolicyWrapper vs SB3 predict() | Max error: `0.00e+00` ✅ |
| ONNX vs PyTorch | Max error: `5.96e-07` ✅ |
| Model size | 0.25 MB |
| Input | `obs (1, 88) float32` |
| Output | `action (1, 2) float32`, range `[-1, 1]` |

**Pipeline stability:**  
All ROS2 nodes (YOLO perception, lidar processor, tactile processor, StateBuilder v4, GazeboEnv) ran without crashes across evaluation episodes. Topic handshake and odometry reset procedures functioned correctly, consistent with Phase 5 behavior.

**VLA interface:**  
VLA intent vector (`obs[79:88]`) is set to all-zeros throughout. The policy runs correctly without VLA input. VLA is preserved as a reserved interface for future integration.

**Conclusion:** Runtime pipeline is stable. ONNX model integrates cleanly into the existing evaluation infrastructure. ✅

---

## V — Safety Validity

The SNN safety monitor (`snn_emergency_node.py`) implements a **Leaky Integrate-and-Fire (LIF)** mechanism. Unlike a simple threshold check, LIF accumulates risk over time — a single noisy reading cannot trigger an emergency stop.

**LIF parameters tested:**

| Parameter Set | threshold | warn_dist_norm | Purpose |
|---------------|-----------|----------------|---------|
| Default | 1.0 | 0.20 (≈2m) | False positive control |
| Demo-sensitive | 0.8 | 0.30 (≈3m) | Trigger path verification |

**Default parameters — false positive control:**  
During normal navigation (no collision), `snn_risk` remains near zero:

```
data: 2.86e-05
data: 2.43e-05
data: 2.07e-05
```

Peak observed during close approach: `~0.85`, below threshold `1.0`.  
`/safety/emergency_stop` remained `False` throughout normal operation.  
**Result: No false positives under default parameters. ✅**

**Demo-sensitive parameters — trigger path verification:**  
With `threshold=0.8`, `warn_dist_norm=0.30`, the SNN accumulated low-level repeated risk signals and triggered emergency spikes:

```
[WARN] SNN emergency spike | risk=0.13 | membrane_reset=0.20
[WARN] SNN emergency spike | risk=0.15 | membrane_reset=0.20
[WARN] SNN emergency spike | risk=0.16 | membrane_reset=0.20
```

`/safety/emergency_stop` published `True`.  
Note: `snn_risk` topic shows post-reset value (0.2), not the peak. Spike confirms membrane exceeded threshold before reset — this is correct LIF behavior.  
**Result: Emergency trigger path verified. ✅**

**Active stop note:**  
`--active-stop` mode (publishing zero `/cmd_vel` on emergency) is implemented but not used in evaluation due to known `/cmd_vel` arbitration conflict with the policy node. This is identified as future work requiring a command arbitration layer.

---

## S — System Auditability

| Item | Status |
|------|--------|
| Per-episode outcome logged (`success/collision/timeout`) | ✅ |
| Camera frames saved per episode (`demo_frames_onnx/`) | ✅ |
| ONNX export script reproducible (`export_onnx.py`) | ✅ |
| SNN node independently startable and observable via `ros2 topic echo` | ✅ |
| Training log records all batch parameters and success rates | ✅ |

---

## Summary

| Dimension | Result |
|-----------|--------|
| T — Task Performance | ✅ ONNX policy runs complete episodes, behavior consistent with PPO |
| R — Runtime Stability | ✅ Pipeline stable, ONNX export numerically verified |
| V — Safety Validity | ✅ No false positives (default), trigger path verified (demo) |
| S — System Auditability | ✅ Outcomes logged, frames saved, scripts reproducible |

**Overall: Deployment robustness audit passed.**

---

## Known Limitations and Future Work

1. **ONNX evaluation sample size is small (n≈4).** A statistically rigorous benchmark would require 20+ episodes per condition.
2. **Active stop arbitration is unresolved.** Simultaneous publication of `/cmd_vel` by policy and SNN requires a command arbitration layer.
3. **VLA not integrated in final training.** VLA was used during imitation learning but removed from PPO training due to high inference cost. It serves as a technical validation only; the intent vector is set to all-zeros in deployment.
4. **Real hardware not tested.** All evaluation is in Gazebo simulation (Ignition).
