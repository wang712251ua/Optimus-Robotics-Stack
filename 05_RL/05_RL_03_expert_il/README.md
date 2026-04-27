# Optimus Robotics Stack

**Phase 5 — Obstacle Avoidance via Reinforcement Learning**
**Part 03 — Expert Data Collection (IL) & Imitation Learning Training**

---

# Part 1 — Implementation (Public)

## What This Part Does

Part 02 established the full sensor pipeline and validated all interface slots. Part 03 builds on that foundation to collect expert driving data and train a neural network policy through imitation learning (IL). The trained policy serves as the starting point for PPO reinforcement learning in Part 04.

Two stages:
1. **Expert Data Collection**: A rule-based expert controller drives the robot through randomized obstacle scenes, and every frame is recorded as training data.
2. **Imitation Learning**: A neural network learns to reproduce the expert's driving behavior from the recorded data. The trained backbone is then handed off to PPO as a pretrained starting point.

---

## Expert Data Collection

### How the Expert Controller Works

Rather than using human teleoperation, a rule-based controller drives the robot automatically. This avoids a key problem with manual control: a human watching the screen has far more information than the robot's sensors provide, so the human's decisions would not be reproducible from the robot's 88-dimensional observation alone.

The rule-based controller makes decisions using only the same sensor data the PPO policy will later see — five LiDAR sectors and the goal direction vector. It follows three priority levels:

1. **Emergency avoidance**: If any forward sector reads below 1.5m, stop and turn hard toward the clearer side.
2. **Normal avoidance**: If any forward sector reads below 2.4m, slow down and steer toward the more open side while biasing toward the goal direction.
3. **Goal navigation**: When no obstacle is near, drive toward the goal with gentle steering corrections.

A low-pass smoothing filter is applied to the output so that consecutive frames do not contain abrupt action changes. Smooth expert data produces a smoother learned policy.

### Scene Randomization

Each episode uses a freshly generated obstacle layout so that the dataset covers diverse spatial configurations rather than memorizing one fixed scene. The scene generator places two to three obstacle vehicles (SUVs and pickup trucks) and one fire hydrant as the navigation target. Three layout modes are available — random scatter, slalom, and L-shape — and the medium difficulty scenes draw from all three.

Obstacle spacing uses dynamic minimum distances based on vehicle dimensions: `(r1 + r2) × 2.8`, which keeps enough gap for the robot to pass between obstacles while still creating a meaningful avoidance challenge.

The fire hydrant target is placed in the far half of the scene, separated from the obstacles, and its world coordinates are written to `goal_info.json` so the collection script can pass the exact coordinates to `GoalManager`.

### Goal Synchronization

A handshake mechanism ensures the robot does not start moving until `state_builder` has confirmed it is computing `goal_relative` from the correct target coordinates. The collection script publishes the goal coordinates repeatedly on `/interface/xai_goal` and reads back `current_goal` from the state message. Only when the two values match within 0.05m does the episode begin.

### Odometry Reset Between Episodes

After each episode the robot is teleported back to the origin using Ignition Gazebo's `set_pose` service. However, teleporting the physical body does not reset the odometry accumulator inside `state_builder`. A reset signal is published on `/interface/reset_odom`, which causes `state_builder` to record the current raw odometry position as a new offset. Subsequent position reads subtract this offset, so the robot's reported position correctly reads near zero after reset.

The new episode does not begin until the robot's reported linear velocity drops below 0.05 m/s, confirming the physical reset has settled before fresh data is recorded.

### Success Criterion

An episode is considered successful when `goal_relative[0]` — the normalized distance to the target — drops below 0.05, corresponding to a physical distance of 2.5m from the robot center to the fire hydrant center. This threshold is set larger than the robot-plus-hydrant contact distance (approximately 1.3m) because the LiDAR detects the hydrant as an obstacle and the avoidance layer begins deflecting the robot at around 2.5m. Declaring success at 2.5m captures the behavior of "reached the target area" without requiring the robot to push through its own avoidance response.

### Data Format

Each successful episode is stored in an HDF5 file. Each frame contains:

| Field | Shape | Description |
|-------|-------|-------------|
| obs | (T, 88) | Full observation vector |
| action | (T, 2) | Normalized action [-1, 1] |
| next_obs | (T, 88) | Observation at next step |
| reward | (T,) | Decomposed reward values |
| done | (T,) | Episode termination flag |

A parallel JSON file records every frame in a richer format that includes GRPO fields, xAI interface slots, and BCI interface slots, all initialized to null for offline back-filling by DeepSeek in future.

### Collection Results

| Scene | Episodes | Avg Steps | Success Rate |
|-------|----------|-----------|--------------|
| Easy  | 100      | ~280      | 100%         |
| Medium| 100      | ~330      | 100%         |

Total frames: **67,325** across both scenes.

---

## Imitation Learning

### Network Architecture

The same network is used for both IL training and PPO training, so the weights can be transferred directly. The network has two parts:

**Backbone** (shared between IL and RL):
```
Linear(88 → 256) → LayerNorm → ReLU → Linear(256 → 128) → ReLU
```

LayerNorm after the first layer handles the mixed input scales — GNN features are in roughly [-2, 2] while some other fields span different ranges — without requiring manual normalization of each field.

**Action head** (IL training, replaced by PPO's own head during RL):
```
Linear(128 → 64) → ReLU → Linear(64 → 2) → Tanh × [0.5, 1.0]
```

The Tanh output is multiplied by a fixed scale vector so that the final values represent physical velocities: linear_x in ±0.5 m/s and angular_z in ±1.0 rad/s. A GRPO adapter slot is reserved as a None attribute for later use in future.

Total parameters: 64,578. This count covers only the policy network. The GNN encoder (encoder_gnn_v2.pth) runs inside state_builder as a preprocessing step and is not part of the trainable policy.

### Training Setup

The expert action stored in h5 is a normalized value in [-1, 1]. The network's forward pass outputs physical velocity (after multiplying by scale). Training target is therefore `action_norm × scale`, converting the stored normalized action to physical velocity so the loss compares quantities in the same units as the network output.

The loss function weights angular_z twice as heavily as linear_x, because angular errors in steering have a larger impact on trajectory quality than proportional errors in forward speed:

```
loss = MSE(pred_linear, target_linear) × 1.0
     + MSE(pred_angular, target_angular) × 2.0
```

Optimizer: AdamW with lr=3e-4 and weight_decay=1e-4. Scheduler: CosineAnnealingLR over 80 epochs, decaying to 5% of the initial rate. Early stopping with patience=15 epochs saves the best validation checkpoint.

### Training Results

| Metric | Value |
|--------|-------|
| Total frames | 67,325 |
| Train / Val split | 90% / 10% |
| Epochs run | 80 |
| Best val loss | 0.0292 |
| Final train loss | 0.0187 |

Val loss of 0.0292 represents a large improvement over a naive zero-prediction baseline (which would produce a loss of approximately 0.375). The small gap between train and val loss (0.019 vs 0.029) indicates the model generalizes rather than memorizing specific trajectories.

### In-Simulation Evaluation

After training, the IL policy was loaded into Gazebo and run for 10 episodes in the medium scene without the rule-based expert. The model controlled the robot directly from the 88-dim observation.

| Metric | Value |
|--------|-------|
| Episodes | 10 |
| Success rate | 100% (10/10) |
| Avg steps | 445 |
| Verdict | ✅ Qualified as PPO initialization |

The action log shows smooth, consistent behavior: angular_z values in the range [-0.55, 0.53] with no abrupt reversals, and `depth_min` held between 0.18 and 0.23 throughout, indicating the model learned to maintain a safe buffer from obstacles without explicit programming.

---

## Repository Structure 

```
05_RL/
└── 05_RL_03_expert_il/
    ├── scripts/
    │   ├── expert_master.py          # Master controller: node launch, scene loop, data collection
    │   ├── collect_expert.py         # ROS2 collection node: robot control + h5 + JSON recording
    │   ├── rule_based_expert.py      # Rule-based expert: 3-priority obstacle avoidance + goal nav
    │   ├── generate_scene.py         # Random scene generator: random / slalom / lshape layouts
    │   ├── eval_il.py                # In-simulation IL policy evaluator
    │   ├── train_il.py               # Imitation learning training script
    │   ├── optimus_policy_net.py     # Shared network: OptimusPolicyNet + OptimusValueNet
    │   ├── goal_manager.py           # Dynamic goal management with xAI update interface
    │   ├── config.yaml               # Centralized parameters for all scripts
    │   ├── state_builder_v4.py       # update   
    │   └── start_nodes.sh            # Shell script to launch all perception nodes
    ├── data/
    │    ├── expert_trajs_easy.h5          # 100 successful episodes, easy scene
    │    ├── expert_trajs_medium.h5        # 100 successful episodes, medium scene
    │    ├── action_trace_expert_easy.json # Full frame records with interface slots
    │    ├── action_trace_expert_medium.json
    │    ├── collection_report_easy.json   # Collection quality metrics
    │    ├── collection_report_medium.json
    │    └── il_weights/
    │        ├── policy_il.pth             # Full IL model (backbone + action head)
    │        ├── backbone_il.pth           # Backbone only — used to initialize PPO Actor
    │        ├── il_training_report.json   # Loss curves and hyperparameters
    │        └── eval_il_report.json       # In-simulation evaluation results    
    └── README.md
```

---

