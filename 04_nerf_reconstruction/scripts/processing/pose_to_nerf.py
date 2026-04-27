#!/usr/bin/env python3
import json
import os
import numpy as np
import math
from scipy.spatial.transform import Rotation as R

def q_to_mtx(q, t):
    """将四元数和位移转换为 4x4 变换矩阵 (World-to-Vehicle)"""
    r = R.from_quat([q['x'], q['y'], q['z'], q['w']]).as_matrix()
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = [t['x'], t['y'], t['z']]
    return m

# --- 参数配置 ---
INPUT_JSON = "pose_log.json"
OUTPUT_JSON = "transforms.json"
# 相机内参 (基于 SDF: width 640, h_fov 1.047)
W, H = 640, 480
FL_X = FL_Y = W / (2 * math.tan(1.047 / 2)) # 焦距计算

# 相机相对于蓝车中心的偏移 (SDF 定义)
# Round 1: z=0.8, Round 2: z=1.5
CAMERA_X_OFFSET = 0.2
CAMERA_ROT_Z = np.pi / 2.0 # 相机侧向旋转 90 度

with open(INPUT_JSON, 'r') as f:
    poses_data = json.load(f)

out_data = {
    "camera_angle_x": 1.047,
    "fl_x": FL_X,
    "fl_y": FL_Y,
    "k1": 0, "k2": 0, "p1": 0, "p2": 0,
    "cx": W / 2, "cy": H / 2,
    "w": W, "h": H,
    "aabb_scale": 8,
    "frames": []
}

for item in poses_data:
    # 1. 获取车辆在世界系下的位姿
    m_vehicle = q_to_mtx(item['orientation'], item['position'])
    
    # 2. 计算相机相对于车辆的局部变换
    # 注意：根据你的描述，Round 2 的 Z 偏移改为 1.5
    cam_z = 0.8 if item['round'] == 1 else 1.5
    m_offset = np.eye(4)
    m_offset[:3, :3] = R.from_euler('z', CAMERA_ROT_Z).as_matrix()
    m_offset[:3, 3] = [CAMERA_X_OFFSET, 0, cam_z]
    
    # 3. 得到相机在世界系下的位姿 (Camera-to-World)
    m_camera_world = m_vehicle @ m_offset
    
    # 4. 转换到 NeRF/OpenCV 坐标系 (Gazebo Z-up -> NeRF Y-up)
    # 交换坐标轴：Gazebo(x,y,z) -> NeRF(x,z,-y)
    flip_mat = np.array([
        [1, 0, 0, 0],
        [0, 0, -1, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1]
    ])
    final_mat = flip_mat @ m_camera_world @ flip_mat.T
    
    out_data["frames"].append({
        "file_path": item['file_path'],
        "transform_matrix": final_mat.tolist()
    })

with open(OUTPUT_JSON, 'w') as f:
    json.dump(out_data, f, indent=2)

print(f"✅ 已成功转换 {len(out_data['frames'])} 帧数据到 {OUTPUT_JSON}")