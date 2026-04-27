#!/usr/bin/env python3
"""
rl_scene_corridor.py — 走廊障碍地图生成
=========================================
设计：
  机器人宽≈1.7m，需要在障碍车之间穿行
  ABC三组障碍，每组2辆车，组内和组间留4m通道
  目标位置手动选择：近(goal_near)/中(goal_mid)/远(goal_far)

用法：
  python3 rl_scene_corridor.py --group-order ABC --goal near --seed 42
  python3 rl_scene_corridor.py --group-order BAC --goal mid
  python3 rl_scene_corridor.py --clear

ABC组定义：
  A = 左车 + 中车
  B = 左车 + 右车
  C = 右车 + 中车

障碍车方向：
  纵向(yaw=0)：挡住x方向通行，车宽1.9m占用y空间
  横向(yaw=90)：挡住y方向通行，车长4.25m占用y空间
  → 用yaw=90横停，最大化遮挡效果
"""

import argparse
import json
import math
import os
import random
import subprocess
import time

# ==============================================================================
# 常量
# ==============================================================================

WORLD      = "diff_drive"
ROBOT_NAME = "vehicle_blue"
ROBOT_START = (0.0, 0.0, 0.325)

# 车辆尺寸
SUV_L, SUV_W = 4.25, 1.90  # 横停时占y=4.25m，占x=1.90m

# 走廊参数
CORRIDOR_WIDTH  = 14.0   # 走廊总宽（y方向），-7到+7
PASSAGE_WIDTH   = 4.0    # 车辆间通道宽度（机器人1.7m，留余量）
GROUP_SPACING   = 6.0    # 组间x距离
FIRST_GROUP_X   = 6.0    # 第一组距离起点的x距离

# 车辆横停时的x占用宽度（yaw=90时用车宽SUV_W）
CAR_X_WIDTH = SUV_W      # 1.90m

# 目标位置选项
GOAL_POSITIONS = {
    'near': None,   # 第一组和第二组之间
    'mid':  None,   # 第二组和第三组之间
    'far':  None,   # 第三组之后
}

MODELS = {
    "suv":          "https://fuel.gazebosim.org/1.0/openrobotics/models/SUV",
    "fire_hydrant": "https://fuel.gazebosim.org/1.0/openrobotics/models/fire%20hydrant",
}

LAYOUT_FILE = "/tmp/rl_layout.json"

# ==============================================================================
# Gazebo调用（与rl_scene.py一致）
# ==============================================================================

def _ign(service, req_type, rep_type, req, timeout=5000):
    cmd = (f"ign service -s {service}"
           f" --reqtype {req_type} --reptype {rep_type}"
           f" --timeout {timeout} --req '{req}'")
    r = subprocess.run(cmd, shell=True, capture_output=True,
                       timeout=timeout/1000+5)
    return r.returncode == 0


def spawn(name, model, x, y, yaw_deg=0.0):
    yaw = math.radians(yaw_deg)
    qw, qz = math.cos(yaw/2), math.sin(yaw/2)
    req = (f'sdf_filename: "{MODELS[model]}", name: "{name}",'
           f' pose: {{position: {{x:{x:.2f}, y:{y:.2f}, z:0.0}},'
           f' orientation: {{w:{qw:.4f}, x:0, y:0, z:{qz:.4f}}}}}')
    ok = _ign(f"/world/{WORLD}/create",
              "ignition.msgs.EntityFactory", "ignition.msgs.Boolean", req)
    print(f"  {'✅' if ok else '❌'} {name}(suv) @ ({x:.1f},{y:.1f}) yaw={yaw_deg:.0f}°")
    return ok


def remove(name):
    return _ign(f"/world/{WORLD}/remove",
                "ignition.msgs.Entity", "ignition.msgs.Boolean",
                f'name:"{name}" type:2', timeout=8000)


def reset_robot():
    x, y, z = ROBOT_START
    req = (f'name:"{ROBOT_NAME}" position:{{x:{x},y:{y},z:{z}}}'
           f' orientation:{{w:1,x:0,y:0,z:0}}')
    _ign(f"/world/{WORLD}/set_pose",
         "ignition.msgs.Pose", "ignition.msgs.Boolean", req, timeout=3000)
    print("🚗 机器人复位")

# ==============================================================================
# 走廊布局计算
# ==============================================================================

def get_group_positions(group_type, group_x, seed_offset=0):
    """
    根据组类型计算两辆车的(x, y, yaw)。
    所有车横停(yaw=90)，用车长4.25m遮挡。

    走廊y范围：-7到+7（共14m）
    左区：y ≈ -4到-5（靠左）
    中区：y ≈  0（居中）
    右区：y ≈ +4到+5（靠右）

    组内两辆车x方向错开：第一辆在group_x，第二辆在group_x + CAR_X_WIDTH + PASSAGE_WIDTH
    组内前后顺序随机（由seed_offset控制）
    """
    # 三个横向位置（横停车辆中心y坐标）
    LEFT_Y   = -4.5
    CENTER_Y =  0.0
    RIGHT_Y  =  4.5

    # 组内两辆车的x位置：前车和后车
    x1 = group_x
    x2 = group_x + CAR_X_WIDTH + PASSAGE_WIDTH + 1.5  # 前后间距 = 车宽 + 通道

    # 根据seed_offset决定哪辆在前
    swap = (seed_offset % 2 == 1)

    if group_type == 'A':   # 左 + 中
        positions = [(LEFT_Y, 90), (CENTER_Y, 90)]
    elif group_type == 'B':  # 左 + 右
        positions = [(LEFT_Y, 90), (RIGHT_Y, 90)]
    elif group_type == 'C':  # 右 + 中
        positions = [(RIGHT_Y, 90), (CENTER_Y, 90)]
    else:
        raise ValueError(f"未知组类型: {group_type}")

    if swap:
        positions = positions[::-1]

    car1_y, car1_yaw = positions[0]
    car2_y, car2_yaw = positions[1]

    return [
        (x1, car1_y, car1_yaw),   # 第一辆
        (x2, car2_y, car2_yaw),   # 第二辆
    ]


def get_goal_x_range(goal_pos, group_xs):
    """
    根据目标位置选项返回目标x坐标范围。
    group_xs: 三组的起始x坐标列表
    """
    # 每组的结束x = 起始x + 两辆车占用的x宽度
    group_end_x = [x + CAR_X_WIDTH * 2 + PASSAGE_WIDTH + 1.5 for x in group_xs]

    if goal_pos == 'near':
        # 第一组结束后到第二组开始前
        return group_end_x[0] + 1.0, group_xs[1] - 1.0
    elif goal_pos == 'mid':
        x_min, x_max = group_end_x[1] + 1.0, group_xs[2] - 1.0
        if x_min >= x_max:
            x_min, x_max = group_end_x[1] + 0.5, group_end_x[1] + 3.0
        return x_min, x_max
    elif goal_pos == 'far':
        # 第三组结束后
        return group_end_x[2] + 2.0, group_end_x[2] + 3.0
    else:
        raise ValueError(f"未知目标位置: {goal_pos}")

# ==============================================================================
# 主生成函数
# ==============================================================================

def generate(group_order='ABC', goal_pos='mid', seed=None):
    print(f"🎲 group_order={group_order} goal_pos={goal_pos} seed={seed}")  # 加这行
    if seed is not None:
        random.seed(seed)
        print(f"🎲 seed={seed}")

    print(f"\n{'='*40}")
    print(f"走廊地图生成  组序={group_order}  目标={goal_pos}")
    print(f"{'='*40}")

    # 验证输入
    if len(group_order) != 3 or any(c not in 'ABC' for c in group_order):
        raise ValueError(f"group_order必须是ABC的排列，如'ABC','BAC'等，当前：{group_order}")

    # 计算三组的x起始坐标
    group_xs = [
        FIRST_GROUP_X,
        FIRST_GROUP_X + (CAR_X_WIDTH * 2 + PASSAGE_WIDTH + 1.5) + GROUP_SPACING,
        FIRST_GROUP_X + (CAR_X_WIDTH * 2 + PASSAGE_WIDTH + 1.5) * 2 + GROUP_SPACING * 2,
    ]

    print(f"  组位置: {[f'{x:.1f}m' for x in group_xs]}")

    # 生成所有障碍车坐标
    all_cars = []
    spawned  = []

    # for i, (gtype, gx) in enumerate(zip(group_order, group_xs)):
    #     seed_offset = random.randint(0, 1)   # 组内前后随机
    for i, (gtype, gx) in enumerate(zip(group_order, group_xs)):
        if gtype == 'A':
            seed_offset = 0  # A组强制左车在前，中间车在后
        elif gtype == 'C':
            seed_offset = 0  # C组强制右车在前，中间车在后
        else:
            seed_offset = random.randint(0, 1)
        cars = get_group_positions(gtype, gx, seed_offset)
        for j, (cx, cy, cyaw) in enumerate(cars):
            all_cars.append({
                'name':  f'obs_g{i+1}{gtype}_c{j+1}',
                'x': cx, 'y': cy, 'yaw': cyaw,
            })

    # 计算目标位置
    x_min, x_max = get_goal_x_range(goal_pos, group_xs)
    goal_x = random.uniform(x_min, x_max)
    goal_y = random.uniform(-2.0, 2.0)   # 目标在走廊中央区域随机

    print(f"\n⏳ 生成{len(all_cars)}辆障碍车...")
    for car in all_cars:
        ok = spawn(car['name'], 'suv', car['x'], car['y'], car['yaw'])
        if ok:
            spawned.append(car)

    print(f"⏳ 生成目标 @ ({goal_x:.1f}, {goal_y:.1f})...")
    goal_ok = spawn("goal_hydrant", "fire_hydrant", goal_x, goal_y)

    # 保存layout
    layout = {
        "level":     "corridor",
        "group_order": group_order,
        "goal_pos":  goal_pos,
        "obstacles": spawned,
        "goal":      {"name": "goal_hydrant", "x": goal_x, "y": goal_y},
        "corridor":  {
            "width":         CORRIDOR_WIDTH,
            "passage_width": PASSAGE_WIDTH,
            "group_spacing": GROUP_SPACING,
            "y_min":         -CORRIDOR_WIDTH/2,
            "y_max":          CORRIDOR_WIDTH/2,
        }
    }
    with open(LAYOUT_FILE, "w") as f:
        json.dump(layout, f, indent=2)

    time.sleep(2.0)
    print(f"\n✅ 完成  障碍:{len(spawned)}辆  目标:{'✅' if goal_ok else '❌'}")
    print(f"   goal=({goal_x:.1f},{goal_y:.1f})")
    return goal_x, goal_y


def clear():
    if not os.path.exists(LAYOUT_FILE):
        print("❌ 找不到layout文件")
        reset_robot()
        return
    with open(LAYOUT_FILE) as f:
        layout = json.load(f)
    names = [o["name"] for o in layout.get("obstacles", [])]
    names.append(layout.get("goal", {}).get("name", "goal_hydrant"))
    print(f"🗑️  清除{len(names)}个实体...")
    for name in names:
        ok = remove(name)
        print(f"  {'✅' if ok else '❌'} {name}")
    os.remove(LAYOUT_FILE)
    reset_robot()

# ==============================================================================
# CLI
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group-order", type=str, default="ABC",
                        help="三组障碍的排列顺序，如ABC/BAC/CAB等")
    parser.add_argument("--goal", type=str, default="mid",
                        choices=["near", "mid", "far"],
                        help="目标位置：near=第1组后/mid=第2组后/far=第3组后")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--clear", action="store_true")
    args = parser.parse_args()

    if args.clear:
        clear()
    else:
        generate(
            group_order=args.group_order.upper(),
            goal_pos=args.goal,
            seed=args.seed,
        )
