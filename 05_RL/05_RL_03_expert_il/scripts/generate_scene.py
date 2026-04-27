#!/usr/bin/env python3
"""
generate_scene.py
=================
场景生成脚本（基于 random_spawn_v3.py 升级）

主要改动（相对 random_spawn_v3.py）：
  1. 从 config.yaml 读取参数，不再硬编码
  2. 障碍车间距改为动态计算：(r1+r2) × obs_dist_multiplier
  3. 增加 --rotate：随机给指定比例的车转90度（改善YOLO可识别性）
  4. 目标（fire_hydrant）与障碍（suv/truck）分离生成
     目标随机放在 goal 区域，障碍放在走廊
  5. 生成 goal_info.json 供 GoalManager 读取
  6. 保留 random_spawn_v3.py 的所有布局模式

运行方式（由 expert_master.py 调用，也可手动运行）：
  python3 generate_scene.py --scene easy
  python3 generate_scene.py --scene medium --mode slalom --seed 42
  python3 generate_scene.py --clear

产出：
  obstacle_layout.json   障碍物列表（spawn 记录）
  goal_info.json         目标位置 → GoalManager 读取
"""

import argparse
import json
import math
import os
import random
import subprocess
import time
from datetime import datetime

import yaml

# ==============================================================================
# 加载配置
# ==============================================================================

_CFG_PATH = os.path.join(os.path.dirname(__file__), 'config.yaml')

def load_cfg():
    with open(_CFG_PATH) as f:
        return yaml.safe_load(f)

CFG = load_cfg()
W   = CFG['world']
S   = CFG['scene']
DIM = CFG['dimensions']

WORLD_NAME  = W['name']
ROBOT_NAME  = W['robot_name']
VEHICLE_X   = W['robot_start'][0]
VEHICLE_Y   = W['robot_start'][1]

SPAWN_DX_MIN = S['spawn_dx_min']
SPAWN_DX_MAX = S['spawn_dx_max']
SPAWN_DY_MIN = S['spawn_dy_min']
SPAWN_DY_MAX = S['spawn_dy_max']
MIN_CAR_DIST = S['min_car_dist']
MIN_OBS_DIST = S['min_obs_dist']
OBS_MULT     = S['obs_dist_multiplier']
SPAWN_WAIT   = S['spawn_wait_sec']

LAYOUT_FILE  = CFG['paths']['layout_file']
GOAL_FILE    = 'goal_info.json'

# ==============================================================================
# 模型库（与 random_spawn_v3.py 一致）
# ==============================================================================

FUEL_MODELS = {
    'fire_hydrant': {
        'url':        'https://fuel.gazebosim.org/1.0/openrobotics/models/fire%20hydrant',
        'z':          0.0,
        'radius':     DIM['fire_hydrant_radius'],
        'yolo_class': 'fire hydrant',
    },
    'truck': {
        'url':        'https://fuel.gazebosim.org/1.0/openrobotics/models/Pickup',
        'z':          0.0,
        'radius':     DIM['truck_radius'],
        'yolo_class': 'truck',
    },
    'suv': {
        'url':        'https://fuel.gazebosim.org/1.0/openrobotics/models/SUV',
        'z':          0.0,
        'radius':     DIM['suv_radius'],
        'yolo_class': 'car',
    },
}

OBSTACLE_TYPE_POOL = ['suv', 'truck', 'suv', 'truck', 'suv']

# ==============================================================================
# Ignition 服务调用
# ==============================================================================

def _ign_call(service, req_type, rep_type, req_str, timeout_ms=5000) -> bool:
    cmd = (
        f'ign service -s {service} '
        f'--reqtype {req_type} '
        f'--reptype {rep_type} '
        f'--timeout {timeout_ms} '
        f"--req '{req_str}'"
    )
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True,
                           text=True, timeout=timeout_ms / 1000 + 5)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def spawn_model(name, model_type, x, y, yaw_deg=0.0, world=WORLD_NAME) -> bool:
    """
    生成模型。yaw_deg=90 让车侧身（方便YOLO识别车头/车侧）。
    Ignition 用四元数，yaw→qz = sin(yaw/2), qw = cos(yaw/2)。
    """
    cfg  = FUEL_MODELS[model_type]
    yaw  = math.radians(yaw_deg)
    qw   = math.cos(yaw / 2)
    qz   = math.sin(yaw / 2)

    req = (
        f'sdf_filename: "{cfg["url"]}", '
        f'name: "{name}", '
        f'pose: {{'
        f'  position: {{x: {x:.2f}, y: {y:.2f}, z: {cfg["z"]}}}, '
        f'  orientation: {{w: {qw:.4f}, x: 0, y: 0, z: {qz:.4f}}}'
        f'}}'
    )
    ok = _ign_call(
        f'/world/{world}/create',
        'ignition.msgs.EntityFactory',
        'ignition.msgs.Boolean',
        req,
    )
    status = '✅' if ok else '❌'
    yaw_str = f' yaw={yaw_deg:.0f}°' if yaw_deg != 0 else ''
    print(f'  {status} [{model_type:15s}] {name} @ x={x:.2f} y={y:.2f}{yaw_str}')
    return ok


def remove_model(name, world=WORLD_NAME) -> bool:
    req = f'name: "{name}" type: 2'
    return _ign_call(
        f'/world/{world}/remove',
        'ignition.msgs.Entity',
        'ignition.msgs.Boolean',
        req,
        timeout_ms=10000,
    )


def reset_robot(world=WORLD_NAME):
    """用 /world/{world}/set_pose 将机器人复位到起点。"""
    rx, ry, rz = W['robot_start']
    req = (
        f'name: "{ROBOT_NAME}" '
        f'position: {{x: {rx}, y: {ry}, z: {rz}}} '
        f'orientation: {{w: 1, x: 0, y: 0, z: 0}}'
    )
    ok = _ign_call(
        f'/world/{world}/set_pose',
        'ignition.msgs.Pose',
        'ignition.msgs.Boolean',
        req,
        timeout_ms=3000,
    )
    if ok:
        print(f'🚗 机器人已复位到 ({rx}, {ry}, {rz})')
    else:
        print('⚠️  机器人复位失败，请手动复位')
    return ok

# ==============================================================================
# 位置合法性检查
# ==============================================================================

def is_valid(x, y, existing_pos, existing_types, new_type) -> bool:
    """
    距机器人 >= MIN_CAR_DIST
    距已有障碍 >= (r1+r2) × OBS_MULT（动态间距）
    """
    if math.dist((x, y), (VEHICLE_X, VEHICLE_Y)) < MIN_CAR_DIST:
        return False
    my_r = FUEL_MODELS[new_type]['radius']
    for (ex, ey), et in zip(existing_pos, existing_types):
        other_r  = FUEL_MODELS[et]['radius']
        min_dist = max((my_r + other_r) * OBS_MULT, MIN_OBS_DIST)
        if math.dist((x, y), (ex, ey)) < min_dist:
            return False
    return True

# ==============================================================================
# 布局生成（保留 random_spawn_v3.py 的三种模式）
# ==============================================================================

def _try_place(count, types, pos_fn, label):
    """通用放置循环。pos_fn(i) 返回 (x, y) 候选值（内部随机）。"""
    pos, placed = [], []
    for i in range(count):
        t = types[i]
        for _ in range(300):
            x, y = pos_fn(i)
            if is_valid(x, y, pos, placed, t):
                pos.append((x, y))
                placed.append(t)
                break
        else:
            print(f'  ⚠️  {label} 第{i+1}个找不到合法位置，跳过')
    return pos, placed


def generate_random(count, types):
    def pos_fn(_):
        x = VEHICLE_X + random.uniform(SPAWN_DX_MIN, SPAWN_DX_MAX)
        y = VEHICLE_Y + random.uniform(SPAWN_DY_MIN, SPAWN_DY_MAX)
        return x, y
    return _try_place(count, types, pos_fn, 'random')


def generate_slalom(count, types):
    seg = (SPAWN_DX_MAX - SPAWN_DX_MIN) / max(count, 1)
    def pos_fn(i):
        side  = 1 if i % 2 == 0 else -1
        dx    = SPAWN_DX_MIN + i * seg + random.uniform(0, seg)
        dy    = side * random.uniform(1.5, 3.0)
        return VEHICLE_X + dx, VEHICLE_Y + dy
    return _try_place(count, types, pos_fn, 'slalom')


def generate_lshape(count, types):
    half = max(count // 2, 1)
    def pos_fn(i):
        if i < half:
            dx = SPAWN_DX_MIN + i * 3.5 + random.uniform(-0.5, 0.5)
            dy = random.uniform(2.5, 4.5)
        else:
            dx = SPAWN_DX_MIN + half * 3.5 + random.uniform(-0.5, 0.5)
            dy = random.uniform(SPAWN_DY_MIN + 1, SPAWN_DY_MAX - 1)
        x = VEHICLE_X + dx
        y = VEHICLE_Y + dy
        # 范围裁剪
        x = max(VEHICLE_X + SPAWN_DX_MIN, min(x, VEHICLE_X + SPAWN_DX_MAX))
        y = max(VEHICLE_Y + SPAWN_DY_MIN, min(y, VEHICLE_Y + SPAWN_DY_MAX))
        return x, y
    return _try_place(count, types, pos_fn, 'lshape')

# ==============================================================================
# 目标（fire_hydrant）生成
# ==============================================================================

def place_goal(existing_pos, existing_types) -> tuple:
    """
    在场景远端随机放置 fire_hydrant 作为导航目标。
    返回 (x, y)，写入 goal_info.json。
    """
    for _ in range(500):
        x = VEHICLE_X + random.uniform(SPAWN_DX_MAX * 0.6, SPAWN_DX_MAX)
        y = VEHICLE_Y + random.uniform(SPAWN_DY_MIN * 0.6, SPAWN_DY_MAX * 0.6)
        if is_valid(x, y, existing_pos, existing_types, 'fire_hydrant'):
            return x, y
    # fallback：正前方
    print('  ⚠️  goal 找不到合法位置，使用默认正前方')
    return VEHICLE_X + SPAWN_DX_MAX * 0.8, VEHICLE_Y

# ==============================================================================
# 主逻辑
# ==============================================================================

def run_clear(world):
    if not os.path.exists(LAYOUT_FILE):
        print('❌ 找不到 obstacle_layout.json')
        return
    with open(LAYOUT_FILE) as f:
        layout = json.load(f)
    names = [o['name'] for o in layout.get('obstacles', [])]
    # 同时清除 goal
    if os.path.exists(GOAL_FILE):
        with open(GOAL_FILE) as f:
            goal_info = json.load(f)
        names.append(goal_info.get('name', 'goal_hydrant'))

    print(f'🗑️  清除 {len(names)} 个实体...')
    for name in names:
        ok = remove_model(name, world)
        print(f'  {"✅" if ok else "❌"} {name}')

    for f in [LAYOUT_FILE, GOAL_FILE]:
        if os.path.exists(f):
            os.remove(f)
    print('✅ 清除完成')
    reset_robot(world)


def run_generate(scene, mode, count, rotate_prob, seed, world):
    if seed is not None:
        random.seed(seed)
        print(f'🎲 随机种子: {seed}')

    # 障碍物类型（不含 fire_hydrant，它是目标）
    pool  = OBSTACLE_TYPE_POOL.copy()
    random.shuffle(pool)
    types = [pool[i % len(pool)] for i in range(count)]

    print(f'\n🗺️  场景:{scene} 模式:{mode} 障碍数:{count} 世界:{world}')

    # 生成障碍位置
    if mode == 'slalom':
        positions, types = generate_slalom(count, types)
    elif mode == 'lshape':
        positions, types = generate_lshape(count, types)
    else:
        positions, types = generate_random(count, types)

    # 确定朝向（rotate_prob 比例的车转90度）
    yaws = []
    for t in types:
        if t in ('suv', 'truck') and random.random() < rotate_prob:
            yaws.append(90.0)
        else:
            yaws.append(0.0)

    # 生成目标（在障碍物之后）
    goal_x, goal_y = place_goal(positions, types)

    print(f'⏳ 生成障碍物...')
    spawned = []
    for i, ((wx, wy), t, yaw) in enumerate(zip(positions, types, yaws)):
        name = f'obs_{i}_{t}'
        if spawn_model(name, t, wx, wy, yaw_deg=yaw, world=world):
            spawned.append({
                'name':       name,
                'type':       t,
                'yolo_class': FUEL_MODELS[t]['yolo_class'],
                'world_x':    round(wx, 3),
                'world_y':    round(wy, 3),
                'yaw_deg':    yaw,
                'radius':     FUEL_MODELS[t]['radius'],
            })

    # 生成目标 fire_hydrant
    print(f'⏳ 生成目标（fire_hydrant）...')
    goal_name = 'goal_hydrant'
    goal_ok   = spawn_model(goal_name, 'fire_hydrant', goal_x, goal_y, world=world)
    print(f'  {"✅" if goal_ok else "❌"} 目标 @ x={goal_x:.2f} y={goal_y:.2f}')

    # 写 layout 文件
    with open(LAYOUT_FILE, 'w') as f:
        json.dump({
            'session':   datetime.now().strftime('%Y%m%d_%H%M%S'),
            'scene':     scene,
            'mode':      mode,
            'world':     world,
            'obstacles': spawned,
        }, f, indent=2)

    # 写 goal 文件（GoalManager 读取）
    with open(GOAL_FILE, 'w') as f:
        json.dump({
            'name':    goal_name,
            'world_x': round(goal_x, 3),
            'world_y': round(goal_y, 3),
        }, f, indent=2)

    time.sleep(SPAWN_WAIT)

    print(f'\n✅ 完成！障碍:{len(spawned)}/{count} 目标:{"✅" if goal_ok else "❌"}')
    print(f'   goal位置: ({goal_x:.2f}, {goal_y:.2f})')
    print(f'   采集完成后: python3 generate_scene.py --clear\n')

    return goal_x, goal_y


def main():
    parser = argparse.ArgumentParser(description='场景生成')
    parser.add_argument('--scene',  default='easy',
                        choices=['easy', 'medium'])
    parser.add_argument('--mode',   default=None,
                        choices=['random', 'slalom', 'lshape'],
                        help='不指定则按 config.yaml 中 scene 配置随机选')
    parser.add_argument('--count',  type=int, default=None,
                        help='不指定则按 config.yaml 中 scene 配置')
    parser.add_argument('--clear',  action='store_true')
    parser.add_argument('--world',  default=WORLD_NAME)
    parser.add_argument('--seed',   type=int, default=None)
    parser.add_argument('--no-obstacles', action='store_true',
                    help='只生成目标，不生成障碍物（调试用）')
    args = parser.parse_args()

    if args.clear:
        run_clear(args.world)
        return

    scene_cfg    = S[args.scene]
    count        = args.count if args.count else scene_cfg['obstacle_count']
    mode         = args.mode  if args.mode  else random.choice(scene_cfg['modes'])
    rotate_prob  = scene_cfg['rotate_prob']

    count = 0 if args.no_obstacles else count

    run_generate(
        scene       = args.scene,
        mode        = mode,
        count       = count,
        rotate_prob = rotate_prob,
        seed        = args.seed,
        world       = args.world,
    )


if __name__ == '__main__':
    main()
