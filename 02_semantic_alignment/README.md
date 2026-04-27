# Optimus Robotics Stack

**Phase 2 — Semantic Alignment (YOLO + VLA)**

---

# Part 1 — Phase 2 Implementation

## Objectives

Phase 2 establishes:

1. **Real-time geometric perception via YOLOv8**
2. **Low-frequency semantic interpretation via VLA**
3. **Strict decoupling between geometry and language**
4. **Asynchronous multi-modal audit mechanism**
5. **Shadow logging extended to semantic channels**

Completion criteria:

* YOLO publishes ≥ 10 Hz multi-object detections
* VLA publishes ≤ 2 Hz semantic occupancy
* Robot remains fully operable when VLA is disabled
* No language model output directly drives control
* Semantic–geometric alignment traceable in logs

---

## Architectural Principle (Upgraded)

Phase 2 introduces semantic perception while preserving the State Constitution defined in Phase 1.

Key invariant:

> Geometry drives control.
> Semantics informs analysis.
> Language never directly outputs action.

---

## Multi-Modal Role Separation

### A — YOLOv8 (Primary Geometric Perception)

File: `yolo_multi_perception_node.py`

Responsibilities:

* Detect up to N objects per frame
* Normalize bbox to image-relative coordinates
* Publish structured array:

```
[count,
 class_id_1, x1, y1, w1, h1, conf1,
 class_id_2, x2, y2, w2, h2, conf2,
 ...]
```

Properties:

* Real-time
* Policy-visible (A-layer)
* Directly affects obstacle reasoning
* Independent of any language model

---

### B — VLA (Low-Frequency Semantic Module)

File: `vla_grid_node.py`

Role:

* Analyze front camera image at low frequency
* Divide image into 9 equal regions
* Output 9-dimensional occupancy grid:

```
int8[9] vla_grid_occupancy
```

Example:

```
0 0 0
0 1 0
0 1 0
```

Interpretation:

* Semantic spatial abstraction
* No direct STOP / SLOW logic
* No action generation
* Pure perception metadata (C-layer)

Frequency:

* 1 Hz (async)
* Non-blocking
* Does not stall control loop

---

## Why 9-Grid Instead of STOP/SLOW?

Design choice:

Phase 2 outputs **spatial semantic structure**, not decision tokens.

STOP/SLOW conversion is deferred to Phase 5.

Reasons:

* Preserve perception–decision separation
* Maintain phase boundary integrity
* Enable GNN-ready spatial encoding in Phase 3
* Avoid early policy coupling

---

## Model Selection Evolution

During Phase 2, multiple VLA approaches were tested:

| Model                  | Latency | Consistency | Memory(Local GPU) | Final Decision             |
| ---------------------- | ------- | ----------- | ----------------- | -------------------------- |
| PaliGemma-3B-mix-224   | ~2.8s   | unstable    | high(4G)          | dropped                    |
| Claude Sonnet (latest) | ~4–5s   | stable      | low               | dropped (latency too high) |
| Claude Haiku (current) | ~1.3s   | stable      | low               | selected                   |

Observations:

* PaliGemma exhibited inconsistent spatial localization. 
* This may be due to model limitations or a need for improvement prompts. 
* Switched to API-based models to avoid local GPU memory constraints during experimentation and studied the upper limit of model performance.
* Larger Claude models were reliable but too slow.
* Current selected model offers best latency–stability balance.

All intermediate scripts retained under:

```
experimental/02_semantic_alignment/
```

No abandoned code remains in the active ROS stack.

---

## Audit Mechanism (Semantic–Geometric Alignment)

File: `StateBuilder_v2.py`

Mechanism:

* Map nearest YOLO object into grid region
* Compare with VLA occupancy
* Store binary consistency flag in:

```
meta_instruction_slot[0]
```

Interpretation:

* 1.0 → consistent
* 0.0 → not evaluated
* -1.0 → mismatch

Audit data recorded but does not influence control.

---

## Shadow Logging Extension

File: `trace_recorder.py`

New semantic channels recorded:

```
yolo_multi
vla_grid
vla_intent_enum (reserved)
audit_slot
```

All fields logged to `action_trace.json`.

No semantic feedback injected into runtime control.

---

## Repository Structure (Phase 2)

```
02_semantic_alignment/
├── scripts/
│   ├── run_scene.py                        # The Carla script is used to verify the execution.
│   ├── optimus_interfaces/
│   │   ├── msg/
│   │   │   └── OptimusState.msg            # Update relevant fields
│   │   ├── StateBuilder_v2.py
│   │   └── trace_recorder.py
│   └── optimus_controls/
│       ├── yolo_multi_perception_node.py
│       └── vla_grid_node.py
└── README.md

experimental/
├── 02_semantic_alignment/
│   ├── perception_hub.py                   # YOLO & VLA ROS nodes save memory
│   ├── yolo_node.py                        # YOLO single node 
│   ├── verify_yolo.py                      # Verify YOLO memory usage and latency with COCO data
│   ├── test_vla_quant.py                   # Verify paligemma-3b-mix-224 memory usage and latency
│   ├── test_vla_capability.py              # Test paligemma-3b-mix-224 discrimination ability with coco data
│   ├── run_scene_stress.py
│   ├── vla_debug_carla.py                  # The impact of three Prompt schemes on the sensitivity of paliemema-3b-mix-224
│   ├── vla_describe.py                     # Diagnostic capabilities of paligemma-3b-mix-224 in understanding CARLA scenarios
│   ├── vla_full_self_test.py               # Test Model Latency
│   ├── verify_vision_env.py                # Generate images with and without obstacles to test the model
│   ├── vla_robot_stress_test.py            # Test and compare the latency of different models
│   ├── vla_consistency_audit.py            # Test the consistency of the model's image understanding
│   ├── vla_capability_prober.py            # Let the model describe its own capabilities and find the appropriate prompt
│   ├── vla_grid_occupancy_test.py          # Divide the image into a 9-grid layout and have the model output the occupancy status
│   └── generate_multi_lane_dataset.py      # Multiple vehicles are generated simultaneously to verify the model's ability to check multiple bodies
```

Deprecated or exploratory scripts isolated to prevent architectural drift.

---

## Explicit Exclusions (Phase 2)

* No STOP/SLOW control tokens
* No RL training
* No reward shaping
* No GNN integration
* No VLA-to-action mapping

Semantics exist, but do not command.

---
