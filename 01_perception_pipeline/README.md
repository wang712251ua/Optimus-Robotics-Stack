# Optimus Robotics Stack

**Phase 1 — Perception Pipeline**

---

## Part 0 — Continuity Context (From Phase 0)

Phase 1 builds strictly on the canonical interface defined in Phase 0.

No backward-incompatible changes were introduced to previously validated infrastructure.

The following components remain unchanged:

* ROS2 package: `optimus_interfaces`
* Core message: `OptimusState.msg`
* CARLA server–client compatibility
* `/cmd_vel` publication mechanism

Phase 1 extends the interface but does not invalidate Phase 0 guarantees.

---

# Part 1 — Phase 1 Implementation 

## Objectives

Phase 1 establishes:

1. **State S three-layer constitution**
2. **Strict separation between observation, supervision, and metadata**
3. **Shadow logging protocol for offline analysis**
4. **Minimal physical feedback validation**

Completion criteria:

* State published at 10 Hz
* A/B/C layers co-exist without leakage
* Action and state are independently observable
* JSON export is stable and machine-readable
* CARLA vehicle can respond to control once (verification only)

---

## State Constitution (A/B/C Separation)

`OptimusState.msg` upgraded to include structured layers:

### A — Observation (Policy-visible)

* `robot_velocity`
* `robot_heading`
* `tactile_embedding` (fixed 16D)
* `collision_proximity_flag`
* `depth_or_distance`
* `bbox_relative_position`
* `bbox_size`

### B — Supervision (Policy-invisible)

* `depth_prediction_target`
* `future_state_proxy`
* `intrinsic_reward` (initialized to 0.0)

### C — Metadata (Non-control context)

* `instruction_id`
* `instruction_embedding`
* `sim_source_flag`
* `vla_intent_t`
* `meta_instruction_slot` (128D, inactive)

No field from B or C is consumed by any control logic.

---

## Tactile Processing Module

File: `tactile_processor.py`

Features:

* IMU and barometer alignment
* Bias removal
* Scale normalization
* Delta-based feature encoding
* Fixed 16-dimensional output

No learnable parameters are introduced.

This module remains a signal-processing block only.

---

## State Publisher

File: `StateBuilder_v1.py`

Responsibilities:

* Connect to CARLA server
* Spawn vehicle if absent (test mode only)
* Retrieve physical state (velocity, heading)
* Aggregate observation fields
* Publish `OptimusState` at 10 Hz

Physical execution verification:

* Temporary `apply_control()` used once to confirm vehicle motion.
* Verification complete.
* Control logic removed after confirmation.

---

## Shadow Logging Protocol

File: `trace_recorder.py`

Function:

* Subscribes to `/optimus_state`
* Subscribes to `/cmd_vel`
* Records structured trace entries to `action_trace.json`

Each record contains:

```
(timestamp,
 observation,
 action,
 supervision,
 meta)
```

Log auto-sync every 50 frames.

No write-back into control pipeline.

---

## Physical Verification

Validation performed:

* CARLA vehicle velocity confirmed non-zero under control.
* Observed `robot_velocity` matches physical response.

This confirms:

```
action → vehicle physics → state update
```

Verification performed once.
Test control removed afterward.

---

## Repository Structure

```
01_perception_pipeline/
├── msg/
│   └── OptimusState.msg
├── scripts/
│   ├── tactile_processor.py
│   ├── StateBuilder_v1.py
│   ├── trace_recorder.py
│   └── test_tactile.py       # test TactileProcessor
└── README.md
```

---

## Explicit Exclusions (Phase 1)

* No YOLO integration
* No VLA inference
* No reinforcement learning
* No reward optimization
* No DeepSeek feedback injection

Shadow logging exists, but no model consumes it.

---
