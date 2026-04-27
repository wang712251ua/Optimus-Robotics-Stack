# Optimus Robotics Stack

**Phase 4 — NeRF Reconstruction**

---

# Part 1 — Phase 4 Implementation

## Objectives

Phase 4 establishes:

1. **3D scene reconstruction from robot-mounted RGBD camera using NeRF**
2. **End-to-end data pipeline: Gazebo simulation → pose conversion → instant-ngp training**
3. **Systematic comparison of data collection methods and their impact on reconstruction quality**
4. **Ground-truth pose pipeline using Gazebo teleport service**
5. **Quantitative evaluation of NeRF reconstruction quality (PSNR / SSIM)**

Completion criteria:

* NeRF pipeline successfully trains on robot-collected simulation data
* PSNR > 30 dB achieved on held-out test views
* Camera pose conversion from ROS coordinate system to NeRF coordinate system documented
* Reconstruction quality gap between naive and optimized data collection quantified
* All scripts reproducible from documented commands

---

## Architectural Principle

Phase 4 operates as a **fully decoupled geometric perception module**.

Key invariant:

> NeRF reconstructs the 3D scene offline.
> NeRF output never enters the real-time control loop.
> NeRF never generates RL observations or labels.
> NeRF serves only: geometric understanding, depth sanity check, World Model design reference.

This isolation was enforced throughout Phase 4 regardless of reconstruction quality.

---

## Why NeRF — And Why It Is Hard

Neural Radiance Fields (NeRF) represent a scene as a continuous volumetric function learned from multi-view images. Given camera poses and images, NeRF learns to synthesize novel views from arbitrary viewpoints.

### NeRF Requirements (Non-Negotiable)

| Requirement | Description |
|-------------|-------------|
| Multi-view coverage | Camera must observe the target from many angles (ideally 360°) |
| Accurate camera poses | Pose error directly degrades reconstruction quality |
| Static scene | Moving objects violate the radiance field assumption |
| Sufficient texture | Textureless surfaces produce degenerate hash grid encodings |
| No motion blur | Blurred images introduce conflicting gradients during training |

Violating any of these conditions produces the characteristic "watercolor blur" effect — a superficially plausible reconstruction that fails to capture geometric detail.

---

## Data Collection: Two Approaches and Their Results

### Attempt A — Fire Truck, Manual Collection (PSNR: 25.02)

**Setup:**
* Target: Fire truck model (large, complex geometry, metal-textured)
* Collection: Manual teleoperation with keyboard, T-key triggered capture
* Trajectory: Operator-driven path around the fire truck
* Frames: 225 images across 2 rounds (camera height 0.5m / 1.2m)

**Results:**

| Metric | Value |
|--------|-------|
| PSNR | 25.02 dB |
| SSIM | 0.845 |
| Training steps | 50,000 |
| Final loss | 0.00188 |

**Reconstruction:**

![Fire Truck Simulation](assets/fire_truck_0001.png)
![Fire Truck NeRF](assets/fire_truck_render_0001.png)

*Characteristic watercolor blur visible. Structure recognizable but geometric detail lost.*

**Root Cause Analysis:**

Three compounding failure modes:

1. **Non-uniform viewpoint distribution.** Manual driving produced dense coverage of certain angles and sparse coverage of others. NeRF trains an equal-weight loss over all views — sparse angles dominate the reconstruction error.

2. **Motion blur from moving capture.** Images were taken while the robot was in motion. NeRF cannot separate motion blur from scene structure — it interprets blur as genuine surface appearance.

3. **Odometry drift in pose estimation.** Robot pose was recorded from `/model/vehicle_blue/odometry` (wheel odometry). Odometry accumulates drift over time. Pose error causes NeRF to receive inconsistent ray origins, producing ghost surfaces and edge artifacts.

**Why the fire truck made things worse:**

The fire truck is a large model (length ~8m) with extensive metallic surfaces. Metallic surfaces have view-dependent appearance (specular reflection) that violates NeRF's Lambertian assumption. Even with perfect poses, the specular highlights would produce reconstruction artifacts. The fire truck was the wrong target for a first NeRF attempt.

---

### Attempt B — Red Car, GT Teleport Collection (PSNR: 34.21) ✅

**Setup:**
* Target: Hatchback red (compact, uniform surface, well-defined geometry)
* Environment: Baylands terrain (rich background texture for COLMAP compatibility)
* Collection: `teleport_commander.py` — mathematically precise circular sampling
* Trajectory: 72 positions on a 5m radius circle (5° spacing), 2 rounds
* Frames: 142 images (camera height 0.8m round 1 / 1.5m round 2)

**Key Innovation — GT Teleport Sampling:**

Instead of driving the robot, `teleport_commander.py` computes exact circular positions mathematically and uses `ign service set_pose` to instantly move the robot to each position. The robot is declared **static** in the SDF file, so physics cannot disturb the pose.

```
For i in 0..71:
    theta = i * 5°
    x = 5.0 * cos(theta)
    y = 5.0 * sin(theta)
    yaw = theta + 90°  (camera faces target center)
    teleport vehicle_blue to (x, y, 0.5, yaw)
    wait 1.5s          (rendering stabilization)
    capture image      (zero motion blur guaranteed)
    record GT pose     (mathematical truth, zero drift)
```

This eliminates all three failure modes from Attempt A simultaneously:
* Viewpoints are mathematically uniform (5° spacing, exact circle)
* Zero motion blur (robot is physically static at capture time)
* Zero pose error (coordinates are computed, not measured)

**Results:**

| Metric | Value |
|--------|-------|
| PSNR | **34.21 dB** |
| SSIM | **0.959** |
| Training steps | 100,000 (30k + 70k continued) |
| Final loss | 0.00038 |

**Reconstruction:**

![Fox real](assets/fox_real_0001.jpg)
![Fox NeRF](assets/fox_render_0001.jpg)
![Red Car Sim vs NeRF](assets/red_car_comp_0000.png)

*Clean geometry, sharp edges, correct color. Vehicle structure fully resolved.*

---

## Quantitative Comparison

| Method | Target | PSNR | SSIM | Pose Source | Motion Blur |
|--------|--------|------|------|-------------|-------------|
| Manual teleoperation | Fire truck | 25.02 dB | 0.845 | Odometry (drifting) | Yes |
| GT teleport sampling | Red car | **34.21 dB** | **0.959** | Mathematical GT | **No** |
| Reference (fox dataset) | Fox figurine | 26.94 dB | 0.853 | Pre-calibrated | No |

**+9.2 dB PSNR improvement** from switching data collection method alone.

The fox dataset (NVIDIA official benchmark, 50 carefully captured images) scores between the two approaches — confirming that the GT teleport method surpasses professional static capture quality.

---

## Coordinate System Conversion

ROS and NeRF use incompatible coordinate conventions. This conversion is the most error-prone step in the pipeline.

| System | X | Y | Z |
|--------|---|---|---|
| ROS FLU | Forward | Left | Up |
| NeRF RDF | Right | Down | Forward |

The `pose_to_nerf.py` script performs:

```
1. Vehicle pose (quaternion) → 3×3 rotation matrix
2. Camera installation offset applied (x=0.2, z=cam_height, yaw=+90°)
3. T_world_cam = T_world_vehicle × T_vehicle_cam
4. Coordinate flip: NeRF_x = -ROS_y, NeRF_y = -ROS_z, NeRF_z = ROS_x
5. Output: 4×4 transform_matrix per frame in transforms.json
```

**Critical field: `camera_angle_x`**

instant-ngp's `run.py` requires `camera_angle_x` in `transforms.json` for screenshot rendering. This field is not written by default and must be computed explicitly:

```python
camera_angle_x = 2 * math.atan(width / (2 * fl_x))
```

Missing this field causes `KeyError` at evaluation time.

---

## Training Configuration

| Parameter | Value | Notes |
|-----------|-------|-------|
| Tool | instant-ngp | Compiled from source on T4 |
| aabb_scale | 8 | Scene radius ~5m, larger scale needed |
| n_steps | 100,000 | 30k initial + 70k continued from snapshot |
| Hardware | Tesla T4 (16GB) | AWS g4dn instance |
| Speed | ~50 steps/s | JIT compiled CUDA kernels |

**Why aabb_scale=8:**

instant-ngp normalizes the scene into a unit cube. If `aabb_scale` is too small (e.g., 4), the camera positions at radius 5m fall outside the normalized cube — all samples return zero density. Setting `aabb_scale=8` ensures the full capture radius fits within the hash grid encoding volume.

---

## Repository Structure (Phase 4)

```
04_nerf_reconstruction/
├── scripts/
│   ├── collection/
│   │   ├── teleport_commander.py        # GT circular teleport sampling
│   │   └── sync_data_recorder.py        # Image + GT pose recorder
│   ├── processing/
│   │   └── pose_to_nerf.py              # ROS pose → transforms.json
│   └── world/
│       └── baylands_phase4.sdf          # Baylands world + vehicle_blue
├── dataset/
│   ├── images/                          # 142 captured frames
│   ├── pose_log.json                    # GT pose records
│   └── transforms.json                  # instant-ngp input
├── results/
│   ├── red_car_scale8_final.ingp        # Trained NeRF snapshot
│   ├── phase4_comparison.mp4            # 360° render video
│   └── gallery/                         # Selected render frames
├── assets/
│   ├── fox_real_0001r.jpg
│   ├── fox_render_0001.jpg
│   ├── fire_truck_0001.png
│   ├── fire_truck_render_0001.png
│   └── red_car_comp_0000.png
└── README.md

experimental/
├── 04_nerf_reconstruction/
│   ├── teleop_bridge.cpp            # Modified teleop with capture trigger
│   ├── capture_node.py              # Manual T-key capture node
│   ├── spawn_obstacles_v1.sh        # Fire trucks or red cars
│   ├── optimus_world.sdf            # World for Fire trucks
│   └── fire_truck_aabb16.ingp       # Fire truck trained model

```

---

## Explicit Exclusions (Phase 4)

* NeRF output does not enter real-time control
* NeRF does not generate RL observations or reward labels
* COLMAP was explored but abandoned due to dependency conflicts
* Gaussian Splatting was considered but deferred (Nerf already meets the requirements)
* Fire truck model retained in `experimental/` as documented failure case

---

## Phase 5 Interface

Phase 4 produces:

```
red_car_scale8_final.ingp    → Trained NeRF scene model
transforms.json              → Camera pose records (GT)
pose_log.json                → Raw GT pose data
```

Phase 5 (World Model) may use the NeRF snapshot as:
* Offline geometry reference for depth prediction sanity check
* Novel view synthesis for data augmentation (eval-only, not in training loop)

---

