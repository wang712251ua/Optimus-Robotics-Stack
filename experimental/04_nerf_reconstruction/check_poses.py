import json
import math

# 初始位姿 (Spawn Pose)
X0, Y0, Z0 = -7.0, 0.0, 0.325
YAW0 = -1.5708

def verify_world_coords(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)

    print(f"{'Frame':<10} | {'Rel (x, y)':<20} | {'World (X, Y, Z)':<25}")
    print("-" * 65)

    for i, frame in enumerate(data[:20]):
        # 相对坐标 (来自 capture_node.py)
        xr = frame['position']['x']
        yr = frame['position']['y']
        zr = frame['position']['z']

        # 旋转矩阵转换：因为初始 Yaw 是 -pi/2
        # X_w = X0 + (xr * cos(YAW0) - yr * sin(YAW0))
        # Y_w = Y0 + (xr * sin(YAW0) + yr * cos(YAW0))
        xw = X0 + (xr * math.cos(YAW0) - yr * math.sin(YAW0))
        yw = Y0 + (xr * math.sin(YAW0) + yr * math.cos(YAW0))
        zw = Z0 + zr

        rel_str = f"{xr:.3f}, {yr:.3f}"
        world_str = f"{xw:.3f}, {yw:.3f}, {zw:.3f}"
        print(f"{frame['file_path']:<10} | {rel_str:<20} | {world_str:<25}")

if __name__ == "__main__":
    verify_world_coords('pose_log.json')