# Optimus Robotics Stack

**Phase 0 — Interfaces and State**

---

## Part 0 — Data Context (Project-Wide Preparation)

This phase prepares **data conventions and placeholder inputs** required by later phases.
No training, optimization, or model evaluation is performed.

### COCO Image Dataset

* COCO 2017 `train` and `val` splits downloaded and extracted.
* Annotation files available.
* Used only to define **semantic label compatibility** for future perception stages.

### Tactile Dataset

* Multimodal Tactile Texture dataset downloaded and extracted.
* Data integrity verified via `check_tactile.py`.
* Used solely to validate data loading and preprocessing.

> **Note**:
> All datasets are prepared for compatibility checks only.
> They are **not consumed by any learning pipeline in Phase 0**.

---

## Part 1 — Phase 0 Implementation 

### Objectives

Phase 0 establishes **infrastructure correctness and interface stability**.

Completion criteria:

* ROS2 interfaces compile and run.
* State messages can be published and observed.
* Control intent interfaces exist but are not executed.

---

### Environment

* Conda environment: `agi_robot`
* Python: 3.10
* CUDA-compatible PyTorch (CUDA 12.8)
* Core libraries: `ultralytics`, `snntorch`, `pycocotools`

---

### Data Interface

* ROS2 package: `optimus_interfaces`

* Message definition: `OptimusState.msg`

* Active fields:

  * `robot_velocity` (float)
  * `tactile_embedding` (float[128])

* Publishing logic:

  * Implemented in `StateBuilder_v0.py`
  * Publishes `OptimusState` at **10 Hz**
  * Placeholder values permitted

This message definition is treated as a **canonical interface** from Phase 0 onward.

---

### Simulation and Control

* **CARLA**:

  * Server: CARLA 0.9.14 (Docker, offscreen)
  * Client: CARLA 0.9.15 (Python 3.10 compatible)
  * Verified ability to connect and retrieve world state

* **Control Interface**:

  * ROS2 package: `optimus_controls`
  * Node: `teleop_bridge.cpp`
  * Publishes `/cmd_vel`

* **Bridge**:

  * `ros_gz_bridge` forwards `/cmd_vel` from ROS2 to Gazebo transport topics

* **Execution Status**:

  * ROS2 topic publication verified via `echo`
  * Gazebo-side physical motion **not executed** in Phase 0

---

### Repository Structure

```
00_interfaces_and_state/
├── msg/
│   └── OptimusState.msg
├── scripts/
│   ├── check_tactile.py
│   ├── StateBuilder_v0.py
│   └── teleop_bridge.cpp
└── README.md
```

---

### Explicit Exclusions (Phase 0)

* No perception model training
* No policy learning
* No Gazebo physical execution
* No sim-to-real validation

These are intentionally deferred.

---

