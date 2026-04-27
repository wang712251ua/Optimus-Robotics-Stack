# Optimus Robotics Stack

**Phase 5 — Obstacle Avoidance via Reinforcement Learning**
**Part 05 — Decision Alignment & World Model Exploration**

---

# Part 1 — Implementation (Public)

## What This Part Does

Part 04 produced a PPO corridor navigation policy plateauing at 87.5% success rate. Part 05 builds on that trained data to implement three post-training analysis and alignment modules: a GRPO-style trajectory ranking system for offline preference alignment, a one-step depth prediction World Model for physical causality verification, and an exploratory RSSM World Model that benchmarks against the DreamerV3 architecture.

None of these modules modify the PPO policy weights. They operate as offline analysis, alignment signal generation, and architectural exploration — consistent with the Phase 5 constitution that defines the PPO policy as the sole production-level controller.

---

## Modules

### 1. World Model — Simple (One-Step MLP)

A lightweight MLP that learns the mapping `(obs_t, action_t) → depth_sectors_{t+1}`, trained independently from PPO on the corridor trajectory data.

**Architecture:** MLP 90→128→64→5, Sigmoid output
**Input:** obs(88) + action(2) = 90 dimensions
**Output:** predicted next-frame depth_sectors (5 dimensions, normalized [0,1])
**Training data:** 62,487 transition pairs from 6 batches of PPO corridor trajectories

**Results:**

| Metric | Value |
|--------|-------|
| Best val MSE | 0.002483 |
| Rollout 1-step MSE | 0.002648 |
| Rollout 3-step MSE | 0.004045 |
| Rollout 5-step MSE | 0.005793 |

The error growth pattern across rollout steps demonstrates the model has learned genuine physical causality rather than memorization: short-term predictions are accurate; error accumulates predictably as the horizon extends, which is the expected behavior of a model without recurrent memory.

**Design constraints (Phase 5 constitution):**
The World Model is trained as an independent module and is not 
integrated into the PPO training loop.

This design is motivated by two practical considerations at this stage.

First, given limited compute resources, we prioritize a lightweight 
and stable training setup. Decoupling the World Model avoids additional 
training complexity and allows each component to be developed and 
evaluated independently.

Second, the World Model is introduced as an exploratory component to 
test whether predictive modeling of future states can provide useful 
signals in this task. Keeping it separate from the policy ensures that 
its behavior can be analyzed in isolation without affecting the 
baseline control performance.

At this stage, the goal is not to improve policy performance, but to 
validate the feasibility and characteristics of a simple predictive 
model before considering tighter integration in later phases.

---

### 2. GRPO — Group Relative Policy Optimization (Simplified)

A trajectory ranking system that implements the core GRPO concept — group-relative preference learning — using existing PPO trajectory data without retraining the policy.

**Grouping:** Each map seed was run 4 times during PPO training. These 4 episodes form one group (G=4), sharing identical obstacle layout and goal position. 18 valid groups were extracted from 6 batches (72 episodes total; incomplete groups discarded).

**Scoring formula:**
```
score = 2 × success + 1 × normalized_return - 1 × collision - 0.2 × normalized_length
```

Return participates in ranking so that within a group of all-success or all-failure episodes, the relative quality of trajectories is still distinguished.

**Advantage calculation (standard GRPO):**
```
A_i = (score_i - mean(group)) / std(group)
```

**Results:**

| Metric | Value |
|--------|-------|
| Valid groups | 18 |
| Episodes used | 72 |
| Baseline success rate (all trajectories) | 72.2% |
| GRPO-selected success rate (rank=1 per group) | 94.4% |
| Mean within-group score std | 0.8235 |

The baseline vs. GRPO-selected comparison is an oracle upper bound: it shows what success rate would be achieved if the system could always identify and select the best trajectory per group. The within-group std of 0.82 confirms that meaningful diversity exists within groups, validating that the ranking is non-trivial.

**Outputs:**
- `grpo_trace.json`: per-episode group_id, score, rank, advantage, deepseek_score (null, reserved for xAI project)
- `reward_patch_simple.yaml`: action statistics from top-ranked vs. bottom-ranked trajectories, including near-obstacle behavior (depth_min < 0.3)

**xAI interface:** The `deepseek_score` field in `grpo_trace.json` is reserved for the xAI project, where DeepSeek R1 will score trajectories and populate this field to enable full GRPO alignment.

---

### 3. World Model — RSSM (Exploratory)

An exploratory application of a Dreamer-style Recurrent State Space Model (RSSM) 
to the corridor trajectory task. 

At this stage, the objective is to introduce a world model into an existing 
control pipeline and observe its behavior in practice, without assuming 
whether it will provide benefit. The experiment focuses on understanding 
how a latent dynamics model interacts with a structured state-based 
environment, and what characteristics emerge during training and rollout.

**Architecture (five industrial components):**

```
Encoder    : obs(88) → z_obs(32)
GRU        : (h_{t-1}, z_{t-1}, a_{t-1}) → h_t      [causal: no current obs]
Prior      : p(z_t | h_t)                             [history-only imagination]
Posterior  : q(z_t | [h_t, z_obs_t])                 [observation-corrected]
Decoder    : [h_t, z_t] → depth(5)                   [deterministic + stochastic]
```

Causal structure is enforced: the Prior's input is `h_t` from the GRU, which is updated from `(h_{t-1}, z_{t-1}, a_{t-1})` only — the current observation is never seen by the Prior. This is the architectural requirement that enables imagination: predicting future states without sensor input.

**Loss function:**
```
L = MSE(pred_depth, gt_depth) + max(KL(posterior || prior), free_bits)
```

`free_bits = 1.0 nats` is a lower-bound constraint on KL (not a weight adjustment). When KL falls below this threshold, no gradient is applied, preventing the model from optimizing the posterior to match the prior — which would make the latent variable carry no information.

**Result: KL collapse**

| Metric | Value |
|--------|-------|
| Final KL | 1.000 (locked at free_bits floor) |
| Reconstruction MSE | 0.01637 |
| Imagination 1-step MSE | 0.05683 |
| Imagination 3-step MSE | 0.07416 |
| Imagination 5-step MSE | 0.07843 |
| Peak VRAM | 30 MB |

KL annealing (β warmed from 0 to 1 over 20 epochs) was also attempted and produced earlier early-stopping without resolving the collapse.

**Root cause analysis:**

The collapse is not caused by training instability, but by the nature 
of the input representation. The 88-dimensional observation is already 
a highly abstracted and near-deterministic state (GNN latent features 
combined with normalized sensor readings), which largely captures the 
information required to predict the next state.

As a result, there is little additional uncertainty or hidden structure 
for the latent variable to model. The posterior therefore does not gain 
extra information beyond what the prior can already infer from the GRU 
history. 

Under KL regularization, the optimizer naturally minimizes the use of 
the latent variable, treating it as redundant. This leads to KL 
converging to the free_bits floor and the model collapsing to a 
deterministic predictor.

**Comparison against DreamerV3/Crafter:**

To verify that the RSSM implementation itself is correct, DreamerV3 was run on the Crafter environment (64×64 RGB pixel input) using the official codebase. At step 79,188, `train/loss/dyn` reached 1.08 and continued rising — the KL separated from the free_bits floor as expected with high-dimensional visual input.

| | This project (RSSM) | DreamerV3 / Crafter |
|--|--|--|
| Input | 88-dim abstracted state | 64×64 RGB image |
| KL (dyn loss) | 1.000 (collapsed) | 1.08+ (separating) |
| Root cause | Input already deterministic | High-dimensional, compressible |

**Conclusion:** RSSM's advantage requires inputs that contain redundant or compressible information that a latent variable can meaningfully encode. Pre-abstracted numerical state representations do not provide this, making MLP the appropriate architecture for this task.

---

## Evaluation

All evaluation artifacts are collected in `evals/`:

```
evals/
├── metrics_summary.json     ← Full Phase 5 results: PPO, World Model, GRPO, AGI audit
├── world_model_report.json  ← World Model training curves and rollout MSE
└── grpo_report.json         ← GRPO group statistics and before/after comparison
```

**System Components Overview**

| Module | Role in System | Implementation |
|--------|---------------|----------------|
| Perception | Multi-modal state construction | YOLOv8 + LiDAR + tactile + GNN (obs=88) |
| Control Policy | Decision making | PPO policy trained in Gazebo |
| Trajectory Alignment | Post-hoc behavior analysis | GRPO-style ranking and comparison |
| World Model | Predictive modeling exploration | One-step depth prediction (MLP + RSSM) |
| Extension Interface | Future integration | Reserved hooks for xAI / learned evaluators |

---

## Repository Structure

```
05_RL/
└── 05_RL_05_alignment/
    ├── scripts/
    │   ├── world_model_dataset.py      # Sequence dataset loader from ppo_trace.h5
    │   ├── world_model_simple.py       # MLP one-step depth predictor
    │   ├── train_world_model.py        # Independent training script (no PPO coupling)
    │   ├── world_model_rssm.py         # RSSM implementation (Encoder/GRU/Prior/Posterior/Decoder)
    │   ├── grpo_simple.py              # Trajectory grouping, scoring, ranking
    │   ├── eval_phase5.py              # Generates evals/ directory and metrics_summary.json
    │   └── inspect_h5.py              # H5 data validation and field range analysis
    ├── models/
    │   ├── world_model_simple.pth      # Trained MLP world model
    │   └── world_model_rssm.pth        # Trained RSSM (collapsed latent, see report)
    ├── evals/
    │   ├── metrics_summary.json
    │   ├── world_model_report.json
    │   ├── world_model_rssm_report.json
    │   └── grpo_report.json
    ├── grpo_trace.json                 # Per-episode GRPO scores and xAI interface slots
    ├── reward_patch_simple.yaml        # Action statistics from top vs. bottom ranked trajectories
    └── README.md        
```

---

