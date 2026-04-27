import numpy as np
import math

def get_rotation_matrix(yaw):
    return np.array([
        [math.cos(yaw), -math.sin(yaw), 0],
        [math.sin(yaw),  math.cos(yaw), 0],
        [0,              0,             1]
    ])

# 1. 小车世界位姿 (第一帧验证)
X0, Y0, Z0 = -7.0, 0.0, 0.325
YAW0 = -1.5708
T_world_robot = np.eye(4)
T_world_robot[:3, :3] = get_rotation_matrix(YAW0)
T_world_robot[:3, 3] = [X0, Y0, Z0]

# 2. 相机相对小车偏置 (Round 1)
# 相机在车头前方0.2m, 高度0.5m, 向左旋转90度(1.5708 rad)
T_robot_camera = np.eye(4)
T_robot_camera[:3, :3] = get_rotation_matrix(1.5708)
T_robot_camera[:3, 3] = [0.2, 0, 0.5]

# 3. 计算相机世界位姿
T_world_camera = T_world_robot @ T_robot_camera

print("--- 相机世界位姿验证 (Step 2) ---")
print(f"相机 X: {T_world_camera[0, 3]:.4f} (预期在 -7 附近)")
print(f"相机 Y: {T_world_camera[1, 3]:.4f} (预期在 -0.2 附近，因为车头朝下，相机在左侧即世界+X方向)")
print(f"相机 Z: {T_world_camera[2, 3]:.4f} (预期 0.325 + 0.5 = 0.825)")