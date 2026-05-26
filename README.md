# Optimus Robotics Stack

**AGI Full-Stack Project — Robot Body**  
**A full-stack autonomous navigation system built from sensor integration to deployment**

---

## Project Overview

This project builds a complete autonomous mobile robot navigation system entirely from scratch, running in Gazebo (Ignition) simulation on AWS T4 GPU. The robot perceives its environment through a multi-modal sensor stack, reasons about space and obstacles using a graph neural network, and navigates to targets via a reinforcement learning policy trained with curriculum learning.

The system is designed as one of three interconnected projects under the AGI Full-Stack Project umbrella:

| Project | Role | Status |
|---------|------|--------|
| **Robot Body (this project)** | Physical perception, navigation, safety | ✅ Complete |
| **xAI (Brain)** | Trajectory scoring via DeepSeek R1, GRPO alignment | ✅ Complete(Post-Project Patches) |
| **Neuralink (Interface)** | BCI signal integration, human-robot handoff | ✅ Complete(Post-Project Patches) |

Interface slots for xAI and Neuralink are pre-wired throughout this codebase. Cross-project integration is planned for future work.

---

## Demonstration Videos

**Gazebo vs NeRF — Real-Time Simulation vs Neural Radiance Field Reconstruction**  
[![NeRF Demo](https://img.shields.io/badge/YouTube-NeRF_Reconstruction-red)](https://youtu.be/vUr-AB3gbRk)

**Corridor Navigation — PPO Robot Avoiding Obstacles to Reach Fire Hydrant**  
[![PPO Demo](https://img.shields.io/badge/YouTube-Corridor_Navigation-red)](https://youtu.be/ZKy3qIV8Sk0)

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Perception Layer                      │
│  RGBD Camera → YOLOv8 (3D obstacle detection)               │
│  16-line LiDAR → 5-sector distance map                      │
│  Tactile Bumper → 4-direction contact detection             │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                      State Builder (10Hz)                    │
│  GNN Encoder (64-dim) + LiDAR (5) + Goal (3)                │
│  + Robot State (3) + Tactile (4) + VLA (9, reserved)        │
│  → OptimusState: 88-dimensional observation vector          │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                      Control Policy                          │
│  PPO (Stable Baselines3) → ONNX (deployed)                  │
│  88-dim obs → 2-dim action [linear_x, angular_z]            │
│  Best checkpoint: 87.5% success rate (corridor, near-target) │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                    Safety Layer (Phase 6)                    │
│  SNN/LIF Emergency Monitor → /safety/emergency_stop         │
│  Leaky Integrate-and-Fire: accumulates risk over time       │
│  Independent ROS2 node, does not modify policy              │
└─────────────────────────────────────────────────────────────┘
```

---

## Phase Overview

| Phase | Title | Key Deliverable | Result |
|-------|-------|-----------------|--------|
| **Phase 0** | System & Interface Baseline | ROS2 + Gazebo Fortress stable, C++ control node, OptimusState placeholder published, AGI interface slots pre-wired | Infrastructure frozen |
| **Phase 1** | State Space Constitution | State S defined and frozen: A (obs) / B (targets) / C (meta) field classification, 88-dim obs vector, data constitution established | Obs vector frozen, no rollback permitted |
| **Phase 2** | Multi-modal Perception | YOLOv8 real-time detection integrated, VLA introduced at 1–2Hz async, decoupled from control loop | YOLO = sole real-time perception; VLA = semantic-only |
| **Phase 3** | Spatial Abstraction (GNN) | GNN encoder trained on YOLO detections (PyG), Transformer and MLP baselines compared, GNN frozen as feature encoder | GNN selected as feature encoder; used as black-box by RL |
| **Phase 4** | Geometric Enhancement (NeRF) | GT teleport circular sampling, instant-ngp training, ROS→NeRF coordinate conversion documented | PSNR 34.21 dB (+9.2 dB vs manual); NeRF isolated from control loop |
| **Phase 5.1** | Sensor Integration & GNN Rebuild | 16-line LiDAR added, camera self-occlusion fixed, GNN retrained on clean data | Angular MAE: 0.0715 (↓16% vs defective data) |
| **Phase 5.2** | State Instantiation & Interface Validation | Tactile bumper (4-dir), StateBuilder v4 at 10Hz, GoalManager, xAI/BCI interface slots validated | All 3 interface tests: PASS |
| **Phase 5.3** | Imitation Learning | Rule-based expert controller, 67,325 frames collected, IL policy trained | Val loss: 0.0292; in-sim SR: 100% (10/10) |
| **Phase 5.4** | PPO Training (Curriculum) | IL weights → PPO, curriculum from open scene to corridor, batch training protocol | 87.5% SR (near-target); ~67% SR (far, 47.9m, 6 obstacles) |
| **Phase 5.5** | Alignment & World Model | GRPO trajectory ranking (offline), MLP one-step world model, RSSM exploration (DreamerV3) | GRPO oracle: 94.4% vs 72.2% baseline; World Model MSE: 0.0025 |
| **Phase 6** | Deployment Engineering | ONNX export, SNN/LIF safety monitor, TRV robustness audit | ONNX error: 5.96e-07; SNN trigger verified |


---

## Key Technical Results

This project follows a complete robotics learning route: simulation environment → perception → multi-modal state construction → spatial abstraction → expert imitation → reinforcement learning → alignment and world-model exploration → deployment and safety audit.

The purpose was not to stack isolated AI components, but to test how each technology can be introduced without breaking the frozen robot control interface.

---

### 1. Gazebo-Based Robot Simulation as the Main Decision Environment

**Technical choice:** Gazebo / Ignition simulation with ROS2 Humble.

**Why this choice:**
The robot needed a controllable physics environment where perception, collision, LiDAR, tactile feedback, goal navigation, and PPO rollouts could run under one ROS2 control stack. CARLA was useful for visual/data experiments, but Gazebo became the main decision and reinforcement learning environment because it allowed direct robot control, physical contact modeling, and custom sensor integration.

**Application:**
Gazebo provides the main robot body, `/cmd_vel` control path, odometry, RGBD camera, LiDAR, tactile bumpers, and corridor navigation environment.

**Result:**
The project established a stable simulation-control loop:

```text
ROS2 control → Gazebo robot physics → sensors → StateBuilder → policy → /cmd_vel
```

This became the foundation for all later phases.

---

### 2. YOLOv8 for Real-Time Visual Obstacle Detection

**Technical choice:** YOLOv8n pretrained model.

**Why this choice:**
YOLO was selected as the real-time visual perception baseline because it is fast, stable, easy to deploy, and does not require retraining for the simulated object classes used in the project. The goal was not to prove a new detector, but to build a reliable perception input for downstream spatial reasoning.

**Application:**
YOLO detects nearby obstacles from the RGBD camera. The detection boxes are projected into approximate 3D obstacle positions using depth and camera intrinsics, then published as structured obstacle data for StateBuilder.

**Result:**
YOLO became the visual geometry source for the robot’s spatial perception pipeline. It was not fine-tuned; it was used as a stable pretrained perception engine.

---

### 3. VLA / AI Model Integration as Low-Frequency Semantic Perception

**Technical choice:** VLA-style semantic perception using external AI models, later sealed during PPO.

**Application:**  
VLA was used during the early semantic alignment and IL exploration stages as a low-frequency 9-grid semantic signal. It's verified that the VLA model could interpret simulated camera images and identify the rough spatial location of obstacles within the scene, confirming that it had usable environment-level understanding rather than only object-level recognition. Later, during PPO and deployment, the VLA vector was preserved as a 9-dimensional interface slot but set to all zeros.

**Result:**  
The project verified that VLA can provide useful coarse semantic understanding of the simulated robot environment, but continuous use during PPO training was too expensive for the available budget. Therefore, VLA was preserved as a validated but inactive interface: it was used for early semantic verification and IL-stage exploration, then sealed as an all-zero 9-dimensional slot during PPO and deployment.

---

### 4. GNN, Transformer, and MLP Comparison for Spatial Abstraction

**Technical choice:** Graph Neural Network compared against Transformer and MLP baselines.

**Why this choice:**
Obstacle avoidance is a spatial relation problem: the robot, obstacles, body geometry, distances, and goal direction form a structured scene. A GNN was tested because it can encode object relationships more naturally than a flat vector. However, the project did not assume GNN must win; Transformer and MLP baselines were also tested.

**Application:**
YOLO 3D obstacle detections are converted into graph nodes and edges. The GNN encodes the local scene into a 64-dimensional latent vector, which becomes part of the final 88-dimensional robot observation.

**Result:**  
The GNN was selected as the spatial encoder after comparison against Transformer and MLP baselines, because it achieved the best overall trade-off between prediction accuracy, parameter efficiency, and spatial inductive bias. The cleaned Phase5 encoder achieved angular MAE of **0.0715**, improving steering-related prediction compared with the earlier defective-data version. The GNN remains a frozen encoder, not a controller.

---

### 5. LiDAR Sector Scanning for Physical Distance Awareness

**Technical choice:** 16-line LiDAR point cloud converted into 5 normalized distance sectors.

**Why this choice:**  
YOLO provides visual object detection, but it can become unstable near boundary cases such as very close obstacles, partial occlusion, or missed detections. LiDAR was added as a physical distance fallback so the robot would still receive obstacle proximity information even when YOLO temporarily fails or jitters.

**Application:**
The LiDAR processor filters the point cloud by height, removes self-reflections from the robot body, and compresses the scene into five sectors:

```text
front, right-front, left-front, right, left
```

The output is normalized to `[0, 1]` over a 10-meter range: `0.0` means extremely close, while `1.0` means the nearest obstacle in that sector is at or beyond 10 meters.

**Result:**
The policy receives a compact physical distance map that supports corridor navigation and safety monitoring. The same LiDAR signal is later reused by the SNN safety monitor.

---

### 6. Tactile Bumper for Contact-Level Safety Feedback

**Technical choice:** Four-direction tactile bumper with sliding-window contact filtering.

**Why this choice:**
A robot should not rely only on vision or LiDAR. Contact feedback provides a final physical signal when obstacle avoidance has already failed or when geometry sensing is uncertain.

**Application:**
Four virtual tactile bumpers detect front, rear, left, and right contact. A 3-frame sliding window suppresses single-frame simulation noise. The active four tactile values are inserted into the PPO observation, while the message preserves a larger reserved tactile embedding for future BCI integration.

**Result:**
The tactile bumper gives the robot an explicit physical-contact channel and supports both PPO collision handling and later safety monitoring. 

---

### 7. 88-Dimensional Multi-Modal State Fusion

**Technical choice:** Frozen 88-dimensional `OptimusState` observation vector.

**Why this choice:**
The project needed a stable interface that could survive multiple algorithmic phases. Instead of changing the policy input whenever a new module was added, the state vector was frozen and extended carefully.

**Application:**
The final PPO observation is:

```text
[0:64]   GNN spatial latent
[64:69]  LiDAR sectors
[69:72]  goal-relative vector
[72:75]  robot state
[75:79]  tactile contact
[79:88]  VLA intent slot, zeroed in PPO
```

**Result:**
This state design allowed YOLO, LiDAR, tactile, goal navigation, GNN, VLA reservation, IL, PPO, world-model training, GRPO analysis, ONNX deployment, and SNN monitoring to coexist without rewriting the central control interface.

---

### 8. Expert Controller and Imitation Learning as the PPO Starting Point

**Technical choice:** Rule-based expert data collection followed by imitation learning.

**Why this choice:**
Training PPO from random behavior in Gazebo is unstable and inefficient. The robot first needed a reasonable driving prior. Instead of human teleoperation, a rule-based expert was used so that the expert’s actions were based only on the same sensors available to the policy.

**Application:**
The expert controller navigated through randomized scenes using LiDAR sectors and goal direction. The recorded trajectories were used to train an imitation policy.

**Result:**
The system collected **67,325 expert frames**. The IL policy provided a stable initialization for PPO and avoided wasting early RL training on purely random motion. 

---

### 9. PPO Reinforcement Learning with Curriculum Training

**Technical choice:** Stable-Baselines3 PPO with IL weight initialization and staged curriculum.

**Why this choice:**
PPO was chosen as the production-level RL algorithm because it is stable, well-tested, and suitable for continuous control. More experimental alignment methods were kept offline to avoid destabilizing the robot.

**Application:**
Training moved through increasingly difficult environments: open scenes, fixed obstacle scenes, random obstacle scenes, and finally a corridor with six parked vehicles and physical boundary walls.

**Result:**
The best PPO checkpoint, `policy_batch006_final.zip`, reached **87.5% success rate** in the corridor near-target setting. The far-target corridor remained harder, with lower but functional success, showing the system could navigate long structured obstacle courses rather than only short toy scenarios. 

---

### 10. GRPO-Style Offline Trajectory Ranking for Alignment

**Technical choice:** Simplified GRPO-style group-relative trajectory ranking.

**Why this choice:**
The broader AGI project needs a way for the future xAI component to evaluate robot behavior. However, directly letting an LLM or GRPO module modify the live robot policy would be unsafe. Therefore, GRPO was implemented offline as an analysis and ranking tool.

**Application:**
PPO trajectories from the same map seed were grouped. Each trajectory was scored using success, return, collision, and length. Group-relative advantages were computed to identify better behavior within equivalent environments.

**Result:**
GRPO-style ranking selected trajectories with **94.4% success rate** compared with a **72.2% baseline** among all trajectories. This demonstrates that the trajectory pool contains meaningful preference structure that can later be scored by the xAI project. 

---

### 11. One-Step World Model and Industrial-Style RSSM Exploration

**Technical choice:** Two world-model tracks: a simple one-step MLP and a Dreamer-style RSSM.

**Why this choice:**
The project explored whether predictive models could help analyze physical causality. The simple world model tests short-horizon state prediction; the RSSM tests a more industrial world-model architecture similar to Dreamer-style latent dynamics.

**Application:**
The one-step model predicts next-frame LiDAR depth sectors from `(obs, action)`. The RSSM attempts recurrent latent dynamics with prior/posterior structure and KL regularization.

**Result:**
The simple world model achieved **1-step MSE 0.002483** and showed predictable error growth over longer rollouts. The RSSM exposed KL collapse, which became an important engineering lesson: the 88-dimensional robot state is already highly processed and near-deterministic, leaving little hidden uncertainty for a stochastic latent variable to model. The world models remain offline and never enter the PPO control loop. 

---

### 12. NeRF Reconstruction for Offline 3D Geometric Understanding

**Technical choice:** Instant-NGP NeRF reconstruction with ground-truth teleport sampling.

**Why this choice:**
NeRF was included to test 3D environment reconstruction, but only as an offline geometry module. It was intentionally isolated from control to avoid confusing visual reconstruction quality with real-time navigation performance.

**Application:**
Two collection strategies were compared: manual robot driving with odometry poses, and mathematically controlled teleport sampling with ground-truth circular poses.

**Result:**
Manual fire-truck reconstruction reached **PSNR 25.02 dB**. GT teleport sampling on a red car reached **PSNR 34.21 dB / SSIM 0.959**, a **+9.2 dB PSNR improvement**. The key conclusion is that NeRF performance depends heavily on pose accuracy, motion blur elimination, and view coverage, not just model choice. 

---

### 13. ONNX Deployment of the PPO Policy

**Technical choice:** Export PPO actor to ONNX and evaluate through ONNX Runtime.

**Why this choice:**
The final robot should not depend on the training framework for deployment. ONNX converts the learned policy into a lightweight inference artifact.

**Application:**
The PPO actor path was exported from Stable-Baselines3 into `policy.onnx`. A key correction was required: SB3 deterministic action uses action-boundary clamping, not `tanh`, so the wrapper had to reproduce `clamp([-1,1])`.

**Result:**

| Check                        | Result               |
| ---------------------------- | -------------------- |
| PolicyWrapper vs SB3 predict | max error `0.00e+00` |
| ONNX vs PyTorch              | max error `5.96e-07` |
| ONNX model size              | `0.25 MB`            |

The ONNX model was integrated into the existing evaluation flow through `test_policy_onnx.py` and `rl_master.py --eval-onnx-model`. 

---

### 14. SNN / LIF Safety Monitor

**Technical choice:** SNN-style Leaky Integrate-and-Fire emergency monitor.

**Why this choice:**
A deployed robot should not trust the policy network as the only safety layer. The SNN monitor provides an independent safety channel that accumulates risk over time and avoids reacting to one noisy frame.

**Application:**
The SNN node subscribes to `/optimus_state`, combines LiDAR proximity, tactile contact, and speed-close risk, and publishes `/safety/emergency_stop`.

**Result:**
Default parameters produced no false positives during normal navigation. Demo-sensitive parameters triggered emergency spikes and published `emergency_stop=True`, verifying the emergency path. Active `/cmd_vel` override was intentionally not used because it requires a command arbitration layer to avoid topic competition. 

---

### 15. TRV Deployment Robustness Audit

**Technical choice:** Deployment robustness audit instead of a large statistical benchmark.

**Why this choice:**
Phase 6 is a deployment closure stage, not another training phase. The goal is to show the final system is runnable, auditable, and safe to inspect.

**Application:**
TRV was implemented as an audit over four dimensions:

```text
Task Performance
Runtime Stability
Safety Validity
System Auditability
```

**Result:**
The final stack includes ONNX policy evaluation, saved camera frames, episode outcome logs, SNN emergency monitoring, and a written robustness report. This closes the robot project as an engineering system rather than an isolated RL experiment.

---

### Summary of Main Results

| Area                 | Result                                                  |
| -------------------- | ------------------------------------------------------- |
| Simulation stack     | ROS2 + Gazebo robot control loop established            |
| Perception           | YOLOv8 + RGBD projection, 16-line LiDAR, tactile bumper |
| State fusion         | Frozen 88-dimensional multi-modal observation           |
| GNN encoder          | 64-dimensional spatial latent, angular MAE 0.0715       |
| IL data              | 67,325 expert frames                                    |
| PPO policy           | 87.5% corridor near-target success                      |
| GRPO offline ranking | 94.4% selected success vs 72.2% baseline                |
| World model          | 1-step depth prediction MSE 0.002483                    |
| NeRF                 | PSNR 34.21 dB / SSIM 0.959                              |
| ONNX deployment      | ONNX vs PyTorch error 5.96e-07                          |
| Safety               | SNN emergency trigger verified                          |
| Final audit          | TRV deployment robustness report completed              |

---

## Hardware & Infrastructure

| Component | Specification |
|-----------|--------------|
| Instance | AWS g4dn (Tesla T4, 16GB VRAM) |
| OS | Ubuntu 22.04 |
| ROS | ROS2 Humble |
| Simulator | Gazebo Ignition (Fortress) |
| Training framework | Stable Baselines3 (PPO) |
| Deployment | ONNX Runtime |
| Vision | YOLOv8n (pretrained, not fine-tuned) |
| NeRF | instant-ngp (compiled from source) |

---
## Complete File Tree

This repository is organized into three layers:

1. **Final_Deployment_Files** — final ROS2 package snapshots and core runtime/interface files for the completed robot system.
2. **Phase script and results (`00_interfaces_and_state` → `06_deployment_engineering`)** — phase-by-phase development records, scripts, metrics, reports, and artifacts.
3. **experimental** — exploratory scripts used during development. These scripts document alternatives, failed trials, and prototypes; they are not required for the final runtime system.

`Final_Deployment_Files` is not intended to be a minimal dependency list. The actual runtime path depends on ROS2 packages, Gazebo world files, model checkpoints, ONNX artifacts, bridge commands, and phase-specific scripts. Exact execution commands and dependencies are documented in the corresponding phase README files, especially Phase 5 and Phase 6.

```text
Optimus-Robotics-Stack/
│
├── Final_Deployment_Files/                 # Final ROS2 package snapshot
│   │
│   ├── optimus_controls/
│   │   └── src/
│   │       ├── gz_yolo_perception_node_v2.py      # FINAL: YOLO + RGBD 3D perception
│   │       ├── lidar_processor.py                 # FINAL: 16-line LiDAR → 5 sectors
│   │       ├── tactile_processor.py               # FINAL: tactile bumper processing
│   │       ├── teleop_bridge.cpp                  # ROS2 control bridge / early control test
│   │       ├── vla_grid_node_gz.py                # Reserved VLA interface
│   │       ├── verify_depth.py                    # Utility: depth sanity check
│   │       ├── vla_grid_node.py                   # Historical VLA variant
│   │       ├── vla_grid_node_gz_paligemma.py      # Experimental VLA variant
│   │       └── yolo_multi_perception_node.py      # Historical YOLO variant
│   │
│   └── optimus_interfaces/
│       ├── msg/
│       │   └── OptimusState.msg                   # FINAL: frozen robot state interface
│       └── src/
│           ├── state_builder_v4.py                # FINAL: 10Hz multi-modal state fusion
│           ├── goal_manager.py                    # FINAL: dynamic goal management
│           ├── graph_constructor_v2.py            # FINAL: graph construction for GNN encoder
│           ├── encoder_training.py                # GNN encoder definition / training utility
│           ├── encoder_gnn_v2.pth                 # FINAL: frozen GNN encoder weights
│           ├── trace_recorder_v2.py               # Runtime trace logging
│           ├── test_tactile.py                    # Utility: tactile validation
│           ├── StateBuilder_v2.py                 # Historical state builder
│           └── StateBuilder_v3.py                 # Historical state builder
│
├── 00_interfaces_and_state/                      # Phase 0 records
│   └── ...
│
├── 01_perception_pipeline/                       # Phase 1 records
│   └── ...
│
├── 02_semantic_alignment/                        # Phase 2 records
│   └── ...
│
├── 03_policy_learning/                           # Phase 3 records
│   └── ...
│
├── 04_nerf_reconstruction/                       # Phase 4 records
│   └── ...
│
├── 05_RL/                     # Phase 5 records
│   └── ...
│
├── 06_deployment_engineering/                    # Phase 6 records
│   └── ...
│
├── experimental/                                 # Exploratory / discarded / comparison scripts
│   └── ...
│
└── README.md

```

---

## Quick Start — Evaluation

```bash
# Start Gazebo
ign gazebo optimus_world_v2.sdf -s --headless-rendering &

# Run ONNX evaluation (1 episode, far target)
TRAIN_STAGE=stage5 python3 rl_master.py --level 99 --eval \
  --eval-onnx-model ../phase6/deployment/policy.onnx \
  --eval-episodes 1 \
  --eval-goal far \
  2>&1 | tee ../logs/eval_onnx_demo.log

# Optional: run SNN safety monitor in parallel terminal
python3 snn_emergency_node.py
ros2 topic echo /safety/emergency_stop
```

---

## Notes on Planned Integrations

Several components in this codebase reference systems that are designed but not yet implemented:

**xAI (DeepSeek R1):** The `deepseek_score` and `reflection_slot` fields in `grpo_trace.json` are reserved for trajectory scoring by DeepSeek R1. The GRPO adapter slot in the policy network (`self.grpo_adapter = None`) is pre-wired for injection without modifying policy weights.

**Neuralink (BCI):** The `bci_active_flag` and `bci_override_signal` fields in `OptimusState` are validated and functional. Control handoff from PPO to BCI signal requires the Neuralink project implementation.

**VLA:** VLA was used during imitation learning but removed from PPO training due to high inference cost. The 9-dimensional intent vector is set to all-zeros in deployment and the interface is reserved for future reactivation.

These interfaces are preserved as extension points for future exploration. The interfaces are tested and stable; the counterpart projects are planned future work.

---

## Post-Project Patches

After the main project reached completion, three independent modules were developed
to close the planned interface slots that were deferred during the main development
cycle. Each patch connects the robot stack to a different type of external intelligence:
biological signals, large language model judgment, and visual semantic reasoning.

Taken together, these patches move the system from a self-contained RL controller
toward something closer to the original AGI Full-Stack vision — a robot that can
receive input from a human brain, be evaluated by a language model, and interpret
its environment through visual understanding.

| Patch | Module | What it closes |
|-------|--------|----------------|
| 01 | BCI Bridge | Neuralink interface slot (`bci_active_flag`, `bci_override_signal`) |
| 02 | Claude-Assisted GRPO | xAI interface slot (`deepseek_score`, `preference_rank`, `reward_patch`) |
| 03 | VLA Semantic Perception | VLA 9-dimensional intent slot (perception validated, sealed during PPO) |

---

### Patch 01 — BCI: Brain Signals as Robot Commands

The idea behind BCI in robotics is simple and consequential: if a person can
imagine a movement, a machine should be able to detect that intention and act on
it. This matters most for people who have lost motor function — paralysis, ALS,
or limb loss — for whom standard interfaces like keyboards and joysticks are not
accessible. A direct brain-to-robot pathway removes the physical barrier entirely.

This patch demonstrates that pathway end-to-end. A Neural ODE model classifies
motor imagery EEG signals (imagined left/right hand movement) into LEFT, RIGHT,
or NONE. These classifications drive the robot's steering in real time. The robot
moves forward continuously; the brain signal controls direction. An overhead camera
records the full trajectory with a decision overlay — intent, confidence, and
latency visible on every frame.

Physical EEG hardware is not required to validate the pipeline. The test set from
the BCI project is replayed through the same classifier that would process live
signals. The robot's response is live; only the input source differs. Connecting
a real headset requires changing one function call.

**Result:** 95.6% classification accuracy on the test set, ~1.2ms inference
latency per trial, full traversal driven by replayed brain signals.

---

### Patch 02 — Claude as GRPO Scorer: Language Model Preference as Alignment Signal

Standard reinforcement learning reward functions are formulas. They measure what
is easy to count — did the robot reach the goal, did it collide, how many steps
did it take. But two trajectories can score identically on all these counts while
looking very different to anyone watching: one navigates cleanly through a gap,
the other stumbles through by luck. The formula cannot tell them apart.

Large language models can. Given a description of what the robot did — how close
it got, how efficiently it moved, how much it turned — a language model can reason
about which trajectory showed better judgment, and explain why. This is exactly
the kind of evaluation that reward functions struggle to express.

This patch uses Claude to fill the scoring role originally reserved for a dedicated
scoring model to be trained in the xAI project. Claude reads behavioral features
extracted from each trajectory, scores them within their group, and writes a
one-sentence explanation for each decision. These
scores are then used to fine-tune the policy's action head — shifting the robot's
behavior toward what the language model judged as better, without retraining the
full policy or redesigning the reward function.

The result demonstrates something broader than a 12.5% improvement in success
rate: a language model's preference signal, computed offline from trajectory data,
can produce measurable behavioral change in a physical control policy. This opens
a path toward using LLM judgment as a general-purpose training signal for robotics
— not just for this task, but for any scenario where the definition of "good
behavior" is easier to describe in language than to encode in a formula.

The xAI interface slot is now populated. When scoring model(xAI project) is ready, the swap is
one line.

**Result:** +12.5% success rate improvement (75% → 87.5%), collision rate halved
(25% → 12.5%), on unseen scenes with a fixed random seed confirming generalization.

---

### Patch 03 — VLA: Vision to Language to Motion Intent

Visual language models are trained to understand images the way humans do — not
just to detect objects, but to describe spatial relationships, infer context, and
reason about what should happen next. This patch asks whether that capability can
be directed at a robot's camera feed and turned into navigation decisions.

The answer is yes, with an important architectural boundary. Given a robot-perspective image and a structured prompt, Claude Haiku reliably identifies obstacle locations in the left, center, and right regions of the scene, determines which gaps are passable, and suggests the appropriate movement direction. This works across all three tested obstacle configurations — left-center blocked, right-center blocked, and left-right blocked — with correct action output in every case.

The key boundary is between high-level semantic planning and low-level motion control. A language model running at 1 Hz can decide that the robot should turn left, but it should not replace the 10–100 Hz control loop that converts this intent into precise velocity commands using odometry feedback. These two functions belong to different layers of the system. If they are mixed together, the robot can behave unstably. A better architecture keeps them separate: the VLM acts as the planner, while a traditional controller executes the motion.

This patch also documents a methodology for aligning a general-purpose VLM with
a specific robot sensor — how to probe the model's natural vocabulary, validate
output fields incrementally, and write prompts that the model responds to reliably.
This process is transferable to any robot-VLM integration project.

**Result:** 100% scene classification accuracy across three obstacle configurations.
VLA 9-dimensional intent slot validated as an active perception pathway.

---

### Updated Interface Status

| Interface | Main Project | Patch Status |
|-----------|-------------|--------------|
| xAI (`deepseek_score`) | Reserved, null | ✅ Populated by Claude (model(xAI project) swap-ready) |
| Neuralink (`bci_active_flag`) | Validated, inactive | ✅ Active — EEG signals drive robot steering |
| VLA (9-dim intent) | Sealed, all-zeros | ✅ Validated as active perception pathway |

See `07_post_project_patches/README.md` for full implementation details,
evaluation results, and file structure.
