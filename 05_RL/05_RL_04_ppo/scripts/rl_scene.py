#!/usr/bin/env python3
"""
rl_scene.py  —  RL阶段地图生成（第一版）
用法：
  python3 rl_scene.py --level 1          # 生成Level1地图
  python3 rl_scene.py --level 2          # 生成Level2地图
  python3 rl_scene.py --level 1 --seed 42
  python3 rl_scene.py --clear            # 清除所有实体
"""

import argparse, json, math, os, random, subprocess, time

# ==============================================================================
# 常量
# ==============================================================================

WORLD      = "diff_drive"
ROBOT_NAME = "vehicle_blue"
ROBOT_START= (0.0, 0.0, 0.325)

# 车辆真实尺寸（米）
SUV_L, SUV_W     = 4.25, 1.90
TRUCK_L, TRUCK_W = 4.75, 2.10

# 地图范围（机器人出发点为原点）
MAP_X_MIN, MAP_X_MAX =  4.0, 28.0   # 纵深24m
MAP_Y_MIN, MAP_Y_MAX = -8.0,  8.0   # 横向16m
# Level 1 专用范围（集中在近处中间）
L1_X_MIN, L1_X_MAX = 4.0, 14.0
L1_Y_MIN, L1_Y_MAX = -6.0, 6.0

# 障碍物与机器人起点最小距离
MIN_ROBOT_DIST = 5.0

# 安全间距系数（两车最近边缘之间的余量）
SAFETY_GAP = 2.5   # 米，边缘到边缘

# Fuel模型URL
MODELS = {
    "suv":          "https://fuel.gazebosim.org/1.0/openrobotics/models/SUV",
    "truck":        "https://fuel.gazebosim.org/1.0/openrobotics/models/Pickup",
    "fire_hydrant": "https://fuel.gazebosim.org/1.0/openrobotics/models/fire%20hydrant",
}

LAYOUT_FILE = "/tmp/rl_layout.json"

# ==============================================================================
# Gazebo调用
# ==============================================================================

def _ign(service, req_type, rep_type, req, timeout=5000):
    cmd = (f"ign service -s {service}"
           f" --reqtype {req_type} --reptype {rep_type}"
           f" --timeout {timeout} --req '{req}'")
    r = subprocess.run(cmd, shell=True, capture_output=True, timeout=timeout/1000+5)
    return r.returncode == 0

def spawn(name, model, x, y, yaw_deg=0.0):
    yaw = math.radians(yaw_deg)
    qw, qz = math.cos(yaw/2), math.sin(yaw/2)
    req = (f'sdf_filename: "{MODELS[model]}", name: "{name}",'
           f' pose: {{position: {{x:{x:.2f}, y:{y:.2f}, z:0.0}},'
           f' orientation: {{w:{qw:.4f}, x:0, y:0, z:{qz:.4f}}}}}')
    ok = _ign(f"/world/{WORLD}/create",
              "ignition.msgs.EntityFactory", "ignition.msgs.Boolean", req)
    print(f"  {'✅' if ok else '❌'} {name}({model}) @ ({x:.1f},{y:.1f}) yaw={yaw_deg:.0f}°")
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
# 尺寸与间距计算
# ==============================================================================

def get_size(model, yaw_deg):
    """返回车辆在世界坐标下的(半长, 半宽)，考虑旋转。"""
    if model == "suv":
        l, w = SUV_L, SUV_W
    else:
        l, w = TRUCK_L, TRUCK_W
    if abs(yaw_deg) == 90:
        return w/2, l/2   # 横停：长宽互换
    return l/2, w/2

def no_overlap(x, y, model, yaw, placed):
    """检查新车与已放置车辆无重叠（矩形边缘距离 >= SAFETY_GAP）。"""
    hl, hw = get_size(model, yaw)
    # 距机器人起点
    if math.sqrt(x**2 + y**2) < MIN_ROBOT_DIST:
        return False
    for (px, py, pm, pyaw) in placed:
        phl, phw = get_size(pm, pyaw)
        # AABB检查：x方向和y方向都不重叠才算分离
        gap_x = abs(x - px) - hl - phl
        gap_y = abs(y - py) - hw - phw
        # 两个方向中较小的那个是实际最近边缘距离
        min_gap = max(gap_x, gap_y)   # AABB分离轴，任一方向分离即不重叠
        if min_gap < SAFETY_GAP:
            return False
    return True

# ==============================================================================
# 布局生成
# ==============================================================================

POOL = [("suv",0), ("truck",0), ("suv",90), ("truck",0), ("suv",0), ("truck",90)]

def random_obs(count, placed):
    """随机散布障碍物。"""
    result = []
    pool = POOL.copy()
    random.shuffle(pool)
    for i in range(count):
        model, yaw = pool[i % len(pool)]
        for _ in range(500):
            x = random.uniform(L1_X_MIN, L1_X_MAX)
            y = random.uniform(L1_Y_MIN, L1_Y_MAX)
            if no_overlap(x, y, model, yaw, placed + result):
                result.append((x, y, model, yaw))
                break
        else:
            print(f"  ⚠️  第{i+1}个障碍找不到合法位置，跳过")
    return result

def slalom_obs(count, placed):
    """S弯排列：奇偶交替左右，每辆在各自纵向区间内随机。"""
    result = []
    pool = POOL.copy()
    random.shuffle(pool)
    seg = (MAP_X_MAX - MAP_X_MIN) / count
    for i in range(count):
        model, yaw = pool[i % len(pool)]
        side = 1 if i % 2 == 0 else -1
        for _ in range(500):
            x = MAP_X_MIN + i*seg + random.uniform(0.5, seg*0.8)
            # 第3辆车居中，其余左右交替但偏移缩小
            if i == 2:
                y = random.uniform(-1.0, 1.0)
            else:
                y = side * random.uniform(4.0, 6.0)
            if no_overlap(x, y, model, yaw, placed + result):
                result.append((x, y, model, yaw))
                break
        else:
            print(f"  ⚠️  slalom第{i+1}个跳过")
    return result

def enclosure_obs(goal_x, goal_y):
    """
    用6辆车围住消防栓，留一个开口。
    开口方向随机：上/下/左/右四选一。
    围栏中心 = 消防栓位置。
    """
    # 开口方向：0=上(朝机器人) 1=下 2=左 3=右
    opening = random.choice([0, 1, 2, 3])
    GAP = 4.0      # 开口宽度（米），机器人宽1.0m可通过
    FENCE_D = 3.5  # 围栏车辆中心到消防栓中心的距离

    # 6个位置：上中、下中、左中、右中、左上角、右上角（其中开口方向那个去掉）
    # 用4辆横向车（yaw=90）+ 2辆纵向车组成围栏
    # 根据opening决定哪个位置是开口（用两辆车夹出GAP）

    positions = []

    if opening == 0:   # 开口朝上（面向机器人，最简单）
        positions = [
            # (goal_x - FENCE_D,          goal_y, "suv", 90),   # 下
            (goal_x, goal_y - FENCE_D,           "suv",  0),   # 左
            (goal_x, goal_y + FENCE_D,           "suv",  0),   # 右
            # (goal_x + FENCE_D,     goal_y - GAP, "suv", 90),   # 上左（开口左边）
            # (goal_x + FENCE_D,     goal_y + GAP, "suv", 90),   # 上右（开口右边）
        ]
    elif opening == 1:  # 开口朝下（背对机器人，最难）
        positions = [
            (goal_x + FENCE_D,           goal_y, "suv", 90),   # 上
            (goal_x, goal_y - FENCE_D,            "suv",  0),   # 左
            # (goal_x, goal_y + FENCE_D,            "suv",  0),   # 右
            # (goal_x - FENCE_D,     goal_y - GAP,  "suv", 90),   # 下左（开口左边）
            # (goal_x - FENCE_D,     goal_y + GAP,  "suv", 90),   # 下右（开口右边）
        ]
    elif opening == 2:  # 开口朝左
        positions = [
            # (goal_x + FENCE_D,           goal_y,  "suv", 90),   # 上
            (goal_x - FENCE_D,          goal_y,  "suv", 90),   # 下
            (goal_x, goal_y + FENCE_D,             "suv",  0),   # 右
            # (goal_x + GAP, goal_y - FENCE_D,       "suv",  0),   # 左上（开口上边）
            # (goal_x - GAP, goal_y - FENCE_D,       "suv",  0),   # 左下（开口下边）
        ]
    else:               # 开口朝右
        positions = [
            # (goal_x + FENCE_D, goal_y,             "suv", 90),   # 上
            (goal_x - FENCE_D, goal_y,              "suv", 90),   # 下
            (goal_x,           goal_y - FENCE_D,     "suv",  0),   # 左
            # (goal_x + GAP,     goal_y + FENCE_D,       "suv",  0),   # 右上（开口上边）
            # (goal_x - GAP,     goal_y + FENCE_D,       "suv",  0),   # 右下（开口下边）
        ]

    direction = ["上(易)","下(难)","左","右"][opening]
    print(f"  🚧 围栏开口方向：{direction}")
    return [(x, y, m, yaw) for x, y, m, yaw in positions]

def place_goal(placed, x_min=None, x_max=None):
    x_min = x_max *0.6 if x_min is not None else MAP_X_MAX * 0.55
    x_max = x_max if x_max is not None else MAP_X_MAX
    for _ in range(500):
        x = random.uniform(x_min, x_max)
        y = random.uniform(MAP_Y_MIN*0.6, MAP_Y_MAX*0.6)
        if no_overlap(x, y, "fire_hydrant", 0, placed):
            return x, y
    return MAP_X_MAX*0.8, 0.0   # fallback

# ==============================================================================
# 主流程
# ==============================================================================

def generate(level, seed=None):
    if seed is not None:
        random.seed(seed)
        print(f"🎲 seed={seed}")

    print(f"\n{'='*40}")
    print(f"Level {level} 地图生成")
    print(f"{'='*40}")

    # 生成布局
    if level == 0:
        # Stage0：无障碍，只生成消防栓
        goal_x, goal_y = place_goal([], x_min=8.0, x_max=14.0)
        obs = []
    elif level == 11:
        goal_x, goal_y = place_goal([], x_min=8.0, x_max=14.0)
        obs = [(goal_x - 5.0, goal_y, "suv", 0)]
    elif level == 1:
        obs = random_obs(3, [])
    elif level == 2:
        obs = slalom_obs(5, [])
    elif level == 3:
        # 先确定消防栓位置，再围起来
        goal_x, goal_y = place_goal([], x_min=8.0, x_max=16.0)

        obs = enclosure_obs(goal_x, goal_y)
    else:
        raise ValueError(f"Level {level} 暂不支持")

    if level == 0:
        pass   # goal已经在上面生成了
    elif level == 1:
        goal_x, goal_y = place_goal(obs, x_min=L1_X_MIN, x_max=L1_X_MAX)
    elif level == 3:
        pass
    elif level == 11:
        pass  # goal已在上面生成，障碍物也已按goal位置放好
    else:
        goal_x, goal_y = place_goal(obs)

    # Spawn障碍物
    print(f"\n⏳ 生成{len(obs)}个障碍物...")
    spawned = []
    for i, (x, y, model, yaw) in enumerate(obs):
        name = f"obs_{i}_{model}"
        if spawn(name, model, x, y, yaw):
            spawned.append({"name": name, "x": x, "y": y,
                            "model": model, "yaw": yaw})

    # Spawn消防栓
    print(f"⏳ 生成目标...")
    goal_ok = spawn("goal_hydrant", "fire_hydrant", goal_x, goal_y)

    # 保存layout
    layout = {"level": level, "obstacles": spawned,
              "goal": {"name": "goal_hydrant", "x": goal_x, "y": goal_y}}
    with open(LAYOUT_FILE, "w") as f:
        json.dump(layout, f, indent=2)

    time.sleep(2.0)
    print(f"\n✅ 完成  障碍:{len(spawned)}  目标:{'✅' if goal_ok else '❌'}")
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
    parser.add_argument("--level", type=int, choices=[0, 1, 2, 3, 11])
    parser.add_argument("--seed",  type=int, default=None)
    parser.add_argument("--clear", action="store_true")
    args = parser.parse_args()

    if args.clear:
        clear()
    elif args.level is not None:
        generate(args.level, args.seed)
    else:
        parser.print_help()
