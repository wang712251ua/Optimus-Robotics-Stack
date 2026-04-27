#!/usr/bin/env python3
"""
random_spawn_v3.py
职责：为每个采集回合随机生成障碍物布局

使用方法：
  python3 random_spawn_v3.py                    # 随机布局（默认5个）
  python3 random_spawn_v3.py --mode slalom      # 蛇形布局
  python3 random_spawn_v3.py --mode lshape      # L形布局
  python3 random_spawn_v3.py --count 3          # 指定数量
  python3 random_spawn_v3.py --clear            # 清除本次生成的障碍物
  python3 random_spawn_v3.py --seed 42          # 固定布局（复现用）

障碍物种类：fire_hydrant / truck / suv
世界名称：diff_drive
"""

import subprocess
import time
import math
import random
import argparse
import json
import os
from datetime import datetime

# ── 配置 ────────────────────────────────────────────────────────────────────

WORLD_NAME   = "diff_drive"
VEHICLE_X    = 0.0
VEHICLE_Y    = 2.0

SPAWN_DX_MAX = 20.0  # 原14.0，纵向再拉长4米

SPAWN_DX_MIN = 6.0   # 最近障碍推远到6米，给车启动空间

SPAWN_DY_MIN = -4.0  # 横向收窄，障碍集中在中间走廊
SPAWN_DY_MAX =  4.0  # 让车必须在障碍之间穿梭

MIN_OBS_DIST = 4.0
MIN_CAR_DIST = 6.0
SPAWN_WAIT   = 2.0
LAYOUT_FILE  = "obstacle_layout.json"

# ── Fuel模型库 ───────────────────────────────────────────────────────────────

FUEL_MODELS = {
    "fire_hydrant": {
        "url":        "https://fuel.gazebosim.org/1.0/openrobotics/models/fire%20hydrant",
        "z":          0.0,
        "radius":     0.25,
        "yolo_class": "fire hydrant"
    },
    "truck": {
        "url":        "https://fuel.gazebosim.org/1.0/openrobotics/models/Pickup",
        "z":          0.0,
        "radius":     1.2,
        "yolo_class": "truck"
    },
    "suv": {
        "url":        "https://fuel.gazebosim.org/1.0/openrobotics/models/SUV",
        "z":          0.0,
        "radius":     1.0,
        "yolo_class": "car"
    }
}

DEFAULT_TYPE_POOL = [
    "suv",
    "truck",
    "fire_hydrant",
    "fire_hydrant",
    "suv",
]

# ── Spawn / Remove / Reset ────────────────────────────────────────────────────

def spawn_obstacle(name, model_type, x, y, world=WORLD_NAME):
    cfg = FUEL_MODELS[model_type]
    cmd = (
        f'ign service -s /world/{world}/create '
        f'--reqtype ignition.msgs.EntityFactory '
        f'--reptype ignition.msgs.Boolean '
        f'--timeout 5000 '
        f'--req \'sdf_filename: "{cfg["url"]}", '
        f'name: "{name}", '
        f'pose: {{position: {{x: {x:.2f}, y: {y:.2f}, z: {cfg["z"]}}}}}\''
    )
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True,
                           text=True, timeout=15)
        if r.returncode == 0:
            print(f"  ✅ [{model_type:15s}] {name} @ x={x:.2f} y={y:.2f}")
            return True
        print(f"  ❌ spawn失败 [{name}]: {r.stderr.strip()}")
        return False
    except subprocess.TimeoutExpired:
        print(f"  ⚠️  spawn超时 [{name}]")
        return False


def remove_obstacle(name, world=WORLD_NAME):
    cmd = (
        f'ign service -s /world/{world}/remove '
        f'--reqtype ignition.msgs.Entity '
        f'--reptype ignition.msgs.Boolean '
        f'--timeout 5000 '
        f'--req \'name: "{name}" type: 2\''
    )
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True,
                           text=True, timeout=10)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def reset_vehicle(world=WORLD_NAME):
    cmd = (
        f'ign service -s /world/{world}/set_pose '
        f'--reqtype ignition.msgs.Pose '
        f'--reptype ignition.msgs.Boolean '
        f'--timeout 3000 '
        f'--req \'name: "vehicle_blue" '
        f'position: {{x: 0, y: 2, z: 0.325}} '
        f'orientation: {{w: 1, x: 0, y: 0, z: 0}}\''
    )
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode == 0:
        print("🚗 车辆已复位到原点 (0, 2, 0.325)")
    else:
        print("⚠️  车辆复位失败，请手动将车开回起点")

# ── 位置合法性检查（三种模式共用）──────────────────────────────────────────

def is_valid(x, y, existing, obs_type, existing_types):
    """
    距蓝车 >= MIN_CAR_DIST
    距已有障碍 >= (半径之和 × 2.5) 动态间距
    """
    if math.sqrt((x - VEHICLE_X)**2 + (y - VEHICLE_Y)**2) < MIN_CAR_DIST:
        return False
    my_r = FUEL_MODELS.get(obs_type, {}).get("radius", 0.5)
    for idx, (ex, ey) in enumerate(existing):
        other_r  = FUEL_MODELS.get(
            existing_types[idx] if idx < len(existing_types) else "",
            {}).get("radius", 0.5)
        min_dist = max((my_r + other_r) * 2.5, MIN_OBS_DIST)
        if math.sqrt((x - ex)**2 + (y - ey)**2) < min_dist:
            return False
    return True

# ── 布局生成 ──────────────────────────────────────────────────────────────────

def generate_random(count, types):
    """完全随机分布"""
    pos, placed = [], []
    for i in range(count):
        t = types[i] if i < len(types) else "fire_hydrant"
        for _ in range(300):
            wx = random.uniform(VEHICLE_X + SPAWN_DX_MIN,
                                VEHICLE_X + SPAWN_DX_MAX)
            wy = random.uniform(VEHICLE_Y + SPAWN_DY_MIN,
                                VEHICLE_Y + SPAWN_DY_MAX)
            if is_valid(wx, wy, pos, t, placed):
                pos.append((wx, wy)); placed.append(t); break
        else:
            print(f"  ⚠️  random第{i+1}个找不到合法位置，跳过")
    return pos


def generate_slalom(count, types):
    """
    蛇形：i偶数→左侧，i奇数→右侧
    纵向按区段均匀分配，避免堆叠
    """
    pos, placed = [], []
    seg = (SPAWN_DX_MAX - SPAWN_DX_MIN) / max(count, 1)
    for i in range(count):
        t    = types[i] if i < len(types) else "fire_hydrant"
        side = 1 if i % 2 == 0 else -1
        dx_lo = SPAWN_DX_MIN + i * seg
        dx_hi = dx_lo + seg
        for _ in range(300):
            dx = random.uniform(dx_lo, dx_hi)
            dy = side * random.uniform(1.5, 3.0)
            wx = VEHICLE_X + dx
            wy = VEHICLE_Y + dy
            if is_valid(wx, wy, pos, t, placed):
                pos.append((wx, wy)); placed.append(t); break
        else:
            print(f"  ⚠️  slalom第{i+1}个找不到合法位置，跳过")
    return pos


def generate_lshape(count, types):
    """
    L形：前半段左侧纵向排列，后半段远端横向展开
    """
    pos, placed = [], []
    half = max(count // 2, 1)
    for i in range(count):
        t = types[i] if i < len(types) else "fire_hydrant"
        for _ in range(300):
            if i < half:
                dx = SPAWN_DX_MIN + i * 3.5 + random.uniform(-0.5, 0.5)
                dy = random.uniform(2.5, 4.5)
            else:
                dx = SPAWN_DX_MIN + half * 3.5 + random.uniform(-0.5, 0.5)
                dy = random.uniform(SPAWN_DY_MIN + 1, SPAWN_DY_MAX - 1)
            wx = VEHICLE_X + dx
            wy = VEHICLE_Y + dy
            # 范围检查
            if not (VEHICLE_X + SPAWN_DX_MIN <= wx <= VEHICLE_X + SPAWN_DX_MAX):
                continue
            if not (VEHICLE_Y + SPAWN_DY_MIN <= wy <= VEHICLE_Y + SPAWN_DY_MAX):
                continue
            if is_valid(wx, wy, pos, t, placed):
                pos.append((wx, wy)); placed.append(t); break
        else:
            print(f"  ⚠️  lshape第{i+1}个找不到合法位置，跳过")
    return pos

# ── 类型分配 ──────────────────────────────────────────────────────────────────

def assign_types(count):
    pool = DEFAULT_TYPE_POOL.copy()
    random.shuffle(pool)
    return [pool[i % len(pool)] for i in range(count)]

# ── 主程序 ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode',  default='random',
                        choices=['random', 'slalom', 'lshape'])
    parser.add_argument('--count', type=int, default=5)
    parser.add_argument('--clear', action='store_true')
    parser.add_argument('--world', default=WORLD_NAME)
    parser.add_argument('--seed',  type=int, default=None)
    args = parser.parse_args()

    # 清除模式
    if args.clear:
        if not os.path.exists(LAYOUT_FILE):
            print("❌ 找不到 obstacle_layout.json")
            return
        with open(LAYOUT_FILE) as f:
            layout = json.load(f)
        names = [o["name"] for o in layout.get("obstacles", [])]
        print(f"🗑️  清除 {len(names)} 个障碍物...")
        for name in names:
            ok = remove_obstacle(name, world=args.world)
            print(f"  {'✅' if ok else '❌'} {name}")
        os.remove(LAYOUT_FILE)
        print("✅ 清除完成")
        reset_vehicle(world=args.world)
        return

    # 生成模式
    if args.seed is not None:
        random.seed(args.seed)
        print(f"🎲 随机种子: {args.seed}")

    print(f"\n🗺️  模式:{args.mode} 数量:{args.count} 世界:{args.world}")
    print(f"   范围 dx∈[{SPAWN_DX_MIN},{SPAWN_DX_MAX}] "
          f"dy∈[{SPAWN_DY_MIN},{SPAWN_DY_MAX}]\n")

    types = assign_types(args.count)

    if args.mode == 'slalom':
        positions = generate_slalom(args.count, types)
    elif args.mode == 'lshape':
        positions = generate_lshape(args.count, types)
    else:
        positions = generate_random(args.count, types)

    if not positions:
        print("❌ 没有生成任何有效位置")
        return

    types = types[:len(positions)]

    print(f"⏳ 生成 {len(positions)} 个障碍物...")
    spawned = []
    for i, ((wx, wy), t) in enumerate(zip(positions, types)):
        name = f"obs_{i}_{t}"
        if spawn_obstacle(name, t, wx, wy, world=args.world):
            spawned.append({
                "name":       name,
                "type":       t,
                "yolo_class": FUEL_MODELS[t]["yolo_class"],
                "world_x":    round(wx, 3),
                "world_y":    round(wy, 3),
                "radius":     FUEL_MODELS[t]["radius"]
            })

    with open(LAYOUT_FILE, 'w') as f:
        json.dump({
            "session":   datetime.now().strftime('%Y%m%d_%H%M%S'),
            "mode":      args.mode,
            "world":     args.world,
            "obstacles": spawned
        }, f, indent=2)

    print(f"\n⏳ 等待 {SPAWN_WAIT}s 物理引擎稳定...")
    time.sleep(SPAWN_WAIT)

    print(f"\n✅ 完成！{len(spawned)}/{args.count} 个障碍物已生成")
    print(f"   YOLO目标: {list(set(o['yolo_class'] for o in spawned))}")
    print(f"   采集完成后: python3 random_spawn_v3.py --clear\n")


if __name__ == '__main__':
    main()
