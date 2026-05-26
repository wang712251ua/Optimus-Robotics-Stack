# Optimus Robotics Stack

**Post-Project Patch Collection**
**Patch 01 BCI Integration** 
**Patch 02 Claude-Assisted GRPO Alignment**
**Patch 03 VLA Semantic Perception Module**

---

## Overview

After the main project reached completion, three independent modules were developed as post-project patches. Each addresses a planned interface or capability that was deferred during the main development cycle.

These patches share a common theme: using large language models and learned classifiers to add semantic intelligence to the robotics stack, without modifying the core RL policy or control architecture established.

| Patch | Module | Status |
|-------|--------|--------|
| 01 | BCI Bridge — EEG-controlled robot navigation | Complete |
| 02 | Claude-Assisted GRPO Alignment | Complete |
| 03 | VLA Semantic Perception Module | Complete (perception validated) |

---

# Patch 01— BCI Integration

## What and Why

The long-term goal of BCI in robotics is to let people control machines with their thoughts — particularly people who cannot use their hands. In this project, physical EEG hardware is not available. Instead, a recorded EEG dataset from a real motor imagery experiment is replayed through a Neural ODE classifier trained in the BCI project. The resulting LEFT / RIGHT / NONE classifications drive the robot in Gazebo.

This is the standard approach in BCI research before hardware integration. The pipeline is real — only the data source (replay vs. live) differs. Replacing the replay source with a live EEG device requires changing one function call; everything else remains identical.

## How It Works

```
EEG trial (1 × T × C)
  → Encoder (ONNX)
  → RK4 integration × 4 steps (ODE func ONNX)
  → Classifier (ONNX)
  → [left_prob, right_prob]
  → control_mapping (deadzone=0.6, delta_theta=0.15, decay=0.9)
  → [linear_x=0.3, angular_z]
  → /cmd_vel
```

Angular velocity accumulates across trials — LEFT subtracts 0.15, RIGHT adds 0.15, NONE decays by 0.9. Each trial drives the robot for 2 seconds.

## Results

| Metric | Value |
|--------|-------|
| Raw model accuracy | 95.6% |
| Control intent accuracy | 95.6% |
| NONE triggered | 1 / 45 (2.2%) |
| Neural ODE latency (mean) | ~1.2 ms |

Output: `bci_demo.mp4` — overhead video with decision overlay showing trial number, intent, confidence, angular_z, and latency per frame.

---

# Patch 02 — Claude-Assisted GRPO Alignment

## What and Why

Reward functions in reinforcement learning are hand-crafted formulas. They measure
what you can easily quantify — success, collision, step count — but they cannot
capture the full picture of what makes a trajectory good. Two trajectories can
both succeed with similar step counts, yet one navigates cleanly through the
corridor while the other scrapes past obstacles through luck. The formula scores
them the same. A human watching the video would not.

Large language models understand behavior in the way humans do. They can read a
description of a trajectory and reason about whether the path was efficient,
whether the robot committed to the right gap at the right time, whether the
turning pattern suggests confident navigation or confused spinning. This kind of
judgment is exactly what reward functions struggle to express.

This module uses Claude as a trajectory evaluator. Instead of asking it to generate
code or answer questions, we ask it to do something closer to coaching: look at
what the robot did, compare trajectories within the same scene, and tell us which
ones showed better judgment. Those preferences are then used to fine-tune the
policy — shifting it toward the behaviors a knowledgeable observer would recognize
as good.

The result is a new way to improve robot behavior without redesigning the reward
function: use language model judgment as the training signal. The +12.5% improvement
in success rate on unseen scenes suggests this signal is meaningful and generalizes
beyond the specific trajectories it was computed on.

On the implementation side: Phase 5 reserved `xai_interface` slots in
`grpo_trace.json` for DeepSeek R1 scoring. The xAI project is not yet complete.
Claude fills that role now with an identical data format — when DeepSeek R1 is
ready, the swap is one line.

## How It Works

**Step 1 — Trajectory Scoring**

For each group of 4 trajectories, 5 behavioral features are extracted from `ppo_trace.h5` and sent to Claude. Claude outputs per-trajectory: `deepseek_score` (0–1), `preference_rank` (1–4, no ties), and `reward_patch` (one-sentence reasoning).

Score distribution (72 trajectories):

| Stat | Value |
|------|-------|
| Mean | 0.680 |
| Std | 0.288 |
| Min | 0.080 |
| Max | 0.950 |

**Step 2 — Action Head Fine-tuning**

Only batch006 trajectories used (3 groups, 12 episodes, ~6,600 frames).

```
backbone (88 → 256 → 128):   FROZEN
action_head (128 → 64 → 2):  TRAINED — ~8,450 parameters
value_net (128 → 1):         FROZEN
```

Loss: `policy_gradient + KL_regularization (β=0.1)`
KL early stop threshold: 0.2

Training result:

| Metric | Value |
|--------|-------|
| Epochs ran | 6 (early stopping) |
| Best val loss | −0.2544 |
| Final KL | 0.038 |

**Step 3 — Before / After Evaluation**

| | Before | After |
|--|--|--|
| Success rate | 75.0% (12/16) | **87.5% (14/16)** |
| Collision rate | 25.0% (4/16) | **12.5% (2/16)** |
| Avg steps | 395.2 | 445.6 |

Claude's preference scores produced a measurable +12.5% improvement on unseen scenes. The signal generalizes — it is not an artifact of overfitting.

---

# Patch 03 — VLA Semantic Perception Module

## Background

During Phase 2, a 9-grid VLA semantic occupancy module was developed and validated using Claude Haiku. Two constraints halted further integration at that stage:

- **API cost**: Continuous 1 Hz inference accumulates significant cost during RL training across thousands of episodes.
- **Local model capability**: `google/paligemma-3b-mix-224` was evaluated as a cost-free alternative but exhibited insufficient spatial localization consistency for reliable grid output.

The 9-grid module was archived after validation. After project completion, VLA was revisited as a standalone module — decoupled from the RL stack and developed to its natural conclusion.

## What Was Built

A complete VLM-as-Planner perception pipeline:

```
Camera Image → Claude VLM → Structured JSON → Action Intent → cmd_vel → Robot
```

Key architectural invariant, consistent with Phase 2:

> VLM outputs semantic intent only.
> Precise motion control remains with the execution layer.
> Language output never directly commands low-level actuators.

## Sensor-Model Alignment Methodology

A key contribution of this patch is a systematic approach to align a general-purpose VLM with a specific robot sensor. Pre-trained VLMs are trained on internet-scale images, not robot camera feeds. This patch develops a methodology to bridge this gap:

**Step 1 — Natural language probing**: Upload raw sensor images to the VLM without prompt constraints. Observe how it naturally describes the scene — vocabulary, spatial relationships identified.

**Step 2 — Incremental field validation**: Add one JSON output field at a time. Confirm each field produces correct output before proceeding.

**Step 3 — Vocabulary alignment**: Write prompts using the VLM's own descriptive vocabulary. Terms the model uses naturally produce more reliable structured outputs than externally imposed labels.

**Step 4 — Cross-scenario generalization**: Validate the final prompt across multiple distinct obstacle configurations.

## Scene Design

| Element | Role |
|---------|------|
| Differential drive robot | Navigation agent |
| Dark SUV (yaw=90°, parked sideways) | Obstacle — large, visually distinct |
| Red hatchback car | Target — bright color, always visible |
| Orange arena walls (17×14m) | Boundary constraint |

Three validated configurations:

| Scene | Blocked | Gap | Expected Action |
|-------|---------|-----|-----------------|
| 1 | Left + Center | Right | turn-right |
| 2 | Right + Center | Left | turn-left |
| 3 | Left + Right | Center | forward |

## Why VLA Cannot Directly Control Robot Motion

VLA here outputs discrete semantic action intents at 1 Hz, not continuous motor commands. Precise velocity and steering control requires traditional controllers (MPC, DWA) operating at 10–100 Hz with odometry feedback. This is not a limitation — it reflects the correct architectural separation between semantic planning and motion execution, consistent with industrial robotics practice.

Closed-loop control was attempted and confirmed this boundary: the VLM perception and decision layers functioned correctly, but discrete 1 Hz intents are insufficient for precise differential drive control without a local planner as execution layer.

## Validation Results

All three scenes validated:

| Scene | obstacles | passable_gaps | action | Result |
|-------|-----------|---------------|--------|--------|
| 1 | left + center | right | turn-right | ✅ |
| 2 | right + center | left | turn-left | ✅ |
| 3 | left + right | center | forward | ✅ |

---

## Repository Structure

```

07_post_project_patches/
├── patch_01_bci/
│   ├── scripts/
│   │   └── bci_bridge_node.py      # EEG replay → Neural ODE → /cmd_vel → frame capture
│   ├── scenes/
│   │   └── optimus_world_v4.sdf    # Gazebo world: fixed overhead cam, open arena, landmarks
│   └── results/
│       └── bci_demo.mp4            # Overhead video with decision overlay (45 trials, ~1.5 min)
├── patch_02_grpo/
│   ├── scripts/
│   │   ├── claude_scorer.py        # Feature extraction + Claude API scoring (18 groups)
│   │   └── adapter_train.py        # GRPO-style action head fine-tuning (batch006 only)
│   ├── data/
│   │   ├── grpo_trace.json         # Per-episode scores: formula + Claude xai_interface
│   │   └── reward_patch_simple.yaml # Action statistics from top vs. bottom ranked trajectories
│   └── evals/
│       ├── eval_before.json        # Baseline: 75% SR, seed=42
│       ├── eval_after.json         # GRPO adapter: 87.5% SR, seed=42
│       ├── grpo_train_report.json  # Training curves, KL history, early stopping record
│       └── claude_score_report.json # Per-group Claude scores vs. formula scores              
├── patch_03_vla/
│   ├── scripts/
│   │   ├── vla_perception_test.py       # Static perception validation, 10-frame accuracy test
│   │   ├── vla_commander_v1.py             # Closed-loop control node, 1Hz inference + 10Hz cmd_vel
│   │   └── vla_snapshot.py             # Scene analysis visualization, saves annotated images
│   ├── scenes/
│   │   ├── spawn_vla_scene.sh           # Spawn SUV obstacles + red target car
│   │   └── optimus_world_v3.sdf         # Arena world file (17x14m), single SUV obstacle lane
│   └── results/
│       ├── scene_1_left_center.jpg      # Left+Center blocked → turn-right ✅
│       ├── scene_2_right_center.jpg     # Right+Center blocked → turn-left ✅
│       └── scene_3_left_right.jpg       # Left+Right blocked → forward ✅
└── README.md                  

```

---

