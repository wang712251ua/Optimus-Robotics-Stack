# Optimus Robotics Stack

**Phase 5 — Obstacle Avoidance via Reinforcement Learning**
**Part 04 — PPO Training with Curriculum Learning and Corridor Navigation**

---

# Part 1 — Implementation 

## What This Part Does

Part 03 produced an IL-pretrained policy (`policy_il.pth`) that could navigate to targets in open scenes. Part 04 takes that policy as a starting point and applies PPO reinforcement learning to develop robust obstacle avoidance in increasingly complex environments, culminating in a corridor navigation task where the robot must thread through multiple rows of parked vehicles to reach a fire hydrant target.

The training follows a staged curriculum: open scenes first to validate the basic reward structure, then a purpose-built corridor environment with physical boundary walls to force the robot to navigate through obstacles rather than around them.

**Demo video**: [Corridor Navigation — PPO Robot Avoiding Obstacles to Reach Fire Hydrant](https://youtu.be/ZKy3qIV8Sk0)

---

## Network Architecture and IL Weight Transfer

The policy network (`OptimusPolicy`) is a custom SB3 `ActorCriticPolicy` that embeds the IL-pretrained architecture directly into the SB3 training loop:

```
OptimusFeatureExtractor (backbone, frozen during training):
  Linear(88 → 256) → LayerNorm → ReLU → Linear(256 → 128) → ReLU

Action head (trained by PPO):
  Linear(128 → 64) → ReLU → Linear(64 → 2)

Value head (trained by PPO):
  Linear(128 → 1)

GRPO adapter slot: reserved as None, for future xAI integration
```

IL weights are loaded precisely at initialization: backbone weights are mapped directly from `policy_il.pth`, and the action head weights are transferred layer by layer with shape verification. The backbone is frozen throughout training (see design decisions below).

---

## Training Environment

### Observation Space (88 dimensions, frozen from Phase 1)

| Slice | Field | Description |
|-------|-------|-------------|
| [0:64] | gnn_features | GNN encoder latent vector |
| [64:69] | depth_sectors | 5-sector LiDAR distances ∈ [0,1] |
| [69:72] | goal_relative | [dist/50, sin(angle), cos(angle)] |
| [72:75] | robot_state | [linear_v, heading, angular_v] |
| [75:79] | tactile_embedding | [front, rear, left, right] bumper contacts |
| [79:88] | vla_intent | Reserved, zeros (VLA sealed in this phase) |

### Action Space
Normalized `[linear_x, angular_z]` ∈ [-1, 1], scaled to ±0.5 m/s and ±1.0 rad/s at publication.

### Reward Function

```python
REWARD_FORWARD_SCALE     = 5.0    # Per-step reward for reducing distance to goal
REWARD_SUCCESS_BONUS     = 15.0   # One-time bonus on reaching target (within 2.5m)
REWARD_TIME_PENALTY      = -0.03  # Per-step penalty to discourage spinning in place
REWARD_SMOOTH_SCALE      = -0.05  # Penalty for abrupt action changes
COLLISION_PENALTY_PHASE1 = -3.0   # Collision penalty, episode continues (exploration)
COLLISION_PENALTY_PHASE2 = -10.0  # Collision penalty, episode terminates (consolidation)
proximity_bonus          = max(0.0, (0.15 - dist) * 10.0)  # Extra reward within 2.5m
```

---

## Curriculum Stages

Training was organized as discrete batches of 20 episodes each. After each batch, results were reviewed manually and the next batch parameters were set by hand. This approach avoided long Gazebo sessions that caused memory leaks and allowed human judgment at each transition.

| Stage | Level | Obstacles | Backbone | Phase | Best SR |
|-------|-------|-----------|----------|-------|---------|
| 1 | Level 0 | None | Frozen | 1 | ~100% |
| 2 | Level 11 | 1 fixed | Frozen | 1 | ~94% |
| 3 | Level 1 | 3 random | Frozen | 1→2 | ~94% |
| 4 | Corridor | 6 parked (ABC) | Frozen | 2 | 87.5% |

Level 0 (no obstacles) confirmed that the reward structure correctly drives the robot toward the goal. Level 11 introduced a single fixed obstacle between the robot and the target. Level 1 generalized to three randomly placed obstacles. The corridor stage added physical boundary walls and structured obstacle rows.

---

## Corridor Environment Design

### Scene Layout

The corridor (`rl_scene_corridor.py`) places three groups of two SUVs (横停, yaw=90°) at fixed x-intervals. Each group uses one of three configurations:

- **Group A**: left lane + center lane blocked
- **Group B**: left lane + right lane blocked
- **Group C**: right lane + center lane blocked

Group order (e.g., ABC, BAC, CAB) is varied across batches to prevent memorization. Within each group, the two vehicles are staggered in x with a 4m passage between them. The robot must find and use the open lane at each group.

### Physical Boundary Walls

Four static box walls are defined directly in `optimus_world.sdf`:

```
Left wall:  y = +6.8m, x: [4m, 52m], height 1.6m
Right wall: y = -6.8m, x: [4m, 52m], height 1.6m
Front wall: x = 4m, y: [-6.8m, 6.8m]
Rear guard: x = 52m
```

Using physical walls rather than a virtual reward boundary means the LiDAR detects them directly. The robot learns to avoid walls through the same sensor it uses for obstacle avoidance, with no additional reward engineering required.

### Bumper Geometry Adjustment

The original bumper design extended beyond the effective vehicle body, enclosing the protruding wheels and thus enlarging the collision-sensitive region. As a result, collision signals were frequently triggered even when the main body of the robot had not made meaningful contact with obstacles.

To better align collision detection with the actual physical interaction, the bumper length was reduced (from ~2.0 m to ~1.2 m). This adjustment brings the sensing boundary closer to the true vehicle footprint and reduces spurious collision triggers during close but valid maneuvers.

---

## Batch Training Mode

Each training run uses `train_ppo_batch.py`, which exits automatically after `EPISODES_PER_RUN` episodes. The only parameters changed between runs are at the top of the file:

```python
BATCH_ID         = 'batch006'   # Current batch identifier
RESUME_MODEL     = 'path/to/previous_batch_final.zip'
BACKBONE_FROZEN  = True
COLLISION_PHASE  = 2
LEVEL            = 99           # Corridor level
EPISODES_PER_RUN = 20
```

Data from each batch is saved to its own subdirectory (`data/stageN/batchXXX/`) containing `ppo_trace.h5`, trajectory images, and a summary JSON. Batches with anomalous data (goal sync timeout, fixed distance readings) are discarded without affecting other batches.

---
## Training Log Metrics

SB3 prints a summary table after each rollout. The key fields and their interpretation:

| Metric | What it means | Healthy range |
|--------|---------------|---------------|
| ep_len_mean | Average steps per episode. Decreasing means the robot is finding the target more directly. | Decreasing over batches |
| ep_rew_mean | Average cumulative reward. Negative early, should trend toward positive. | Trending upward |
| approx_kl | KL divergence between old and new policy. Too high means the update step is too large. | < 0.02 |
| clip_fraction | Fraction of PPO updates that hit the clip boundary. High values mean gradients are too large. | < 0.1 |
| explained_variance | How well the critic predicts episode returns. Closer to 1.0 is better. | > 0.5 and rising |
| value_loss | Critic loss. Should decrease steadily as value estimation improves. | Decreasing |

---

## Tuning Decisions

Several reward and training parameters were adjusted across batches based on observed behavior:

**Forward scale increased from 2.5 to 5.0**: Early batches showed the robot spinning in place rather than advancing. Increasing the per-step reward for closing distance to the goal gave a stronger directional signal.

**Collision penalty reduced from -5.0 to -3.0 (Phase 1)**: The original penalty was high enough that the robot learned to stop completely rather than risk contact. Reducing it allowed more exploratory behavior near obstacles during the Phase 1 stage.

**Time penalty increased from -0.01 to -0.03**: After the forward scale increase, some episodes showed the robot making slow, circuitous progress. Increasing the time penalty discouraged this without affecting the directional reward.

**Phase 1 → Phase 2 transition**: Phase 1 (collision does not end episode) was used until the success rate stabilized above 70% in a batch. Phase 2 (collision ends episode immediately) was then activated to force the robot to commit to clean paths rather than bumping through.

**One parameter changed per batch**: When multiple parameters were adjusted simultaneously, it was impossible to attribute performance changes to any individual adjustment. The batch format enforced single-variable changes by design.

**Contaminated batches discarded**: Any batch where goal synchronization timeout appeared repeatedly, or where the distance reading stayed fixed across steps, was deleted entirely. Continuing to train on corrupted data would embed incorrect value estimates into the critic that are difficult to remove later.

## Trajectory Visualization

Every episode automatically generates a trajectory image saved to `trajectories/ep_XXXX_RESULT.png`. The image shows:

- Robot path in world coordinates relative to episode start (green=success, red=failure)
- Obstacle vehicle footprints (gray rectangles, approximate)
- Goal position (red star) and 2.5m success radius (orange dashed circle)
- Collision events marked with red ×

This visualization was the primary diagnostic tool throughout training, replacing the need for real-time Gazebo visualization.

---

## Final Results

| Target Position | Distance | Success Rate | Avg Steps |
|----------------|----------|--------------|-----------|
| Near (group 1 end) | ~10m | 93.8% | 499 |
| Mid (group 2 end) | ~20m | 80.0% | — |
| Far (group 3 end) | ~48m | ~67% | — |

The far-target result (67% over 47.9m, threading through all six obstacle vehicles) represents the primary demonstration scenario.

---

## Repository Structure

```
05_RL/
└── 05_RL_04_ppo/
    ├── scripts/
    │   ├── train_ppo_batch.py        # Batch PPO training: fixed episodes per run, manual parameter control
    │   ├── gazebo_env.py             # Gym interface: obs, reward, collision, h5 recording, trajectory images
    │   ├── rl_master.py              # Node launcher: ros_gz_bridge, yolo, tactile, lidar, state_builder
    │   ├── rl_scene.py               # Standard map generator: Level0/11/1/2/3
    │   ├── rl_scene_corridor.py      # Corridor map generator: ABC group layouts, near/mid/far goals
    │   ├── test_policy.py            # Eval script: load model, run episodes, save camera frames + overlay
    │   ├── optimus_policy_net.py     # Shared network definition (OptimusPolicyNet, OptimusValueNet)
    │   ├── state_builder_v4.py       # update
    │   ├── config.yaml               # Training parameter file      
    │   └── optimus_world_v2.sdf      # 4-direction bumper contact processor update
    ├── data/
    │   └── corridor/
    │       ├── batch001/ … batch006/ # Per-batch h5, summary JSON, trajectory images
    │       └── result/ Corridor Navigation PPO Robot Avoiding Obstacles to Reach Fire Hydrant.mp4, ep_0001_SUCCESS.png    
    ├── models/
    │   └── corridor/
    │       ├── policy_batch001_final.zip
    │       ├── ...
    │       └── policy_batch006_final.zip  # Best corridor model (87.5% near-target SR)
    └── README.md

experimental/                          # Tried script storage  
    05_RL/
      └── 05_RL_04_ppo/
           └── train_ppo.py            # Early training script experienced Gazebo memory leaks when training too many episodes.

```

---

