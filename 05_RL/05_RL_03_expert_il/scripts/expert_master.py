#!/usr/bin/env python3
"""
expert_master.py
================
Phase5 Step3 专家数据采集主控脚本

修复记录 v2（整合 Gemini 补丁）：
  1. launch_node 改为 wait_for_topic 确定性检测，不再靠固定 sleep
  2. shutdown_all 改用 os.killpg 彻底清理整个进程组（含 DDS 线程）
  3. NODES 使用真实 topic 名称作为就绪标志
  4. ros_gz_bridge 补回 cmd_vel 桥接（Gemini 版本遗漏）

使用方式：
  # 自动启动所有节点（推荐）
  python3 expert_master.py --scene easy --episodes 3

  # 节点已手动启动时跳过
  python3 expert_master.py --scene easy --episodes 3 --skip-launch

目录结构：
  ~/Robotics/
    my_scripts/      ← 本脚本所在目录
    agi_robot_ws/    ← WS_ROOT
"""

import json
import os
import signal
import subprocess
import sys
import time

import yaml

# ==============================================================================
# 路径配置
# ==============================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WS_ROOT    = os.path.abspath(os.path.join(SCRIPT_DIR, '../agi_robot_ws'))

_CFG_PATH = os.path.join(SCRIPT_DIR, 'config.yaml')
with open(_CFG_PATH) as f:
    CFG = yaml.safe_load(f)

PATHS         = CFG['paths']
SRC_DIR       = PATHS['script_dir']       # src/optimus_controls/src
INTERFACE_DIR = PATHS['interface_dir']    # src/optimus_interfaces/src
GOAL_FILE     = os.path.join(SCRIPT_DIR, PATHS['goal_file'])

# ==============================================================================
# 确定性 topic 检测（替代固定 sleep）
# ==============================================================================

def wait_for_topic(topic_name: str, timeout: float = 15.0) -> bool:
    """
    轮询 ros2 topic list，直到目标 topic 出现才返回 True。
    超时返回 False。
    """
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = subprocess.run(
                ['ros2', 'topic', 'list'],
                capture_output=True, text=True, timeout=2.0)
            if topic_name in r.stdout:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False

# ==============================================================================
# 节点定义（使用真实 topic 作为就绪标志）
# ==============================================================================

NODES = [
    (
        'ros_gz_bridge',
        [
            'ros2', 'run', 'ros_gz_bridge', 'parameter_bridge',
            # 注意：cmd_vel 必须保留，否则车不动
            '/model/vehicle_blue/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/model/vehicle_blue/odometry@nav_msgs/msg/Odometry[ignition.msgs.Odometry',
            '/lidar/points@sensor_msgs/msg/PointCloud2[ignition.msgs.PointCloudPacked',
            '/rgbd_camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/rgbd_camera/depth_image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/world/diff_drive/pose/info@tf2_msgs/msg/TFMessage[ignition.msgs.Pose_V',
            '--ros-args', '-r', '/model/vehicle_blue/cmd_vel:=/cmd_vel',
        ],
        '/model/vehicle_blue/odometry',   # 就绪标志 topic
        15.0,                              # 超时秒数
    ),
    (
        'gz_yolo_perception',
        ['python3', os.path.join(WS_ROOT, SRC_DIR,
                                 'gz_yolo_perception_node_v2.py')],
        '/perception/yolo_3d_obstacles',
        15.0,
    ),
    (
        'vla_grid_node',
        ['python3', os.path.join(WS_ROOT, SRC_DIR, 'vla_grid_node_gz.py')],
        '/perception/vla_grid_occupancy',
        30.0,   # VLA 初始化慢，给 30 秒
    ),
    (
        'tactile_processor',
        ['python3', os.path.join(WS_ROOT, SRC_DIR, 'tactile_processor.py')],
        '/perception/tactile_embedding',
        30.0,   # 同上
    ),
    (
        'lidar_processor',
        ['ros2', 'run', 'optimus_controls', 'lidar_processor.py'],
        '/perception/lidar_sectors',
        15.0,
    ),
    (
        'state_builder',
        ['python3', os.path.join(WS_ROOT, INTERFACE_DIR,
                                 'state_builder_v4.py')],
        '/optimus_state',   # 最终标志：所有上游就绪后才会发布
        20.0,
    ),
]

# ==============================================================================
# 进程管理
# ==============================================================================

_procs: list = []


def launch_node(name: str, cmd: list,
                ready_topic: str, timeout: float) -> subprocess.Popen:
    print(f'  ▶ {name}...', end='', flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        cwd=WS_ROOT,
        start_new_session=True,   # 独立进程组，killpg 可彻底清理
    )

    if wait_for_topic(ready_topic, timeout):
        print(f' ✅ 就绪 (pid={proc.pid}, topic={ready_topic})')
        return proc
    else:
        print(f' ❌ 超时 {timeout}s，未发现 topic: {ready_topic}')
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
        shutdown_all()
        sys.exit(1)


def shutdown_all():
    """用 killpg 彻底清理所有子进程组（含 DDS 线程）。"""
    print('\n🛑 清理所有节点...')
    for proc in reversed(_procs):
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    _procs.clear()
    print('✅ 清场完成')


def launch_all_nodes():
    print('\n=== 启动感知节点 ===')
    for name, cmd, ready_topic, timeout in NODES:
        proc = launch_node(name, cmd, ready_topic, timeout)
        _procs.append(proc)
    print(f'\n✅ 所有节点就绪（共 {len(_procs)} 个）\n')

# ==============================================================================
# 场景管理
# ==============================================================================

def generate_scene(scene: str, seed: int = None) -> tuple:
    cmd = [sys.executable,
           os.path.join(SCRIPT_DIR, 'generate_scene.py'),
           '--scene', scene]
    if seed is not None:
        cmd += ['--seed', str(seed)]

    print(f'\n🗺️  生成场景: {scene}')
    r = subprocess.run(cmd, cwd=SCRIPT_DIR)
    if r.returncode != 0:
        print('❌ 场景生成失败')
        return None, None

    if os.path.exists(GOAL_FILE):
        with open(GOAL_FILE) as f:
            info = json.load(f)
        gx, gy = info['world_x'], info['world_y']
        print(f'   goal 坐标: ({gx:.2f}, {gy:.2f})')
        return gx, gy

    print('❌ goal_info.json 未生成')
    return None, None


def clear_scene():
    subprocess.run(
        [sys.executable,
         os.path.join(SCRIPT_DIR, 'generate_scene.py'),
         '--clear'],
        cwd=SCRIPT_DIR,
    )

# ==============================================================================
# 数据采集
# ==============================================================================

def collect_scene(scene: str, episodes: int,
                  goal_x: float, goal_y: float,
                  save_images: bool = False):
    col = CFG['collection']
    max_steps = (col['max_steps_easy']
                 if scene == 'easy'
                 else col['max_steps_medium'])

    cmd = [
        sys.executable,
        os.path.join(SCRIPT_DIR, 'collect_expert.py'),
        '--episodes',  str(episodes),
        '--scene',     scene,
        '--max-steps', str(max_steps),
        '--goal-x',    str(goal_x),
        '--goal-y',    str(goal_y),
    ]
    if save_images:
        cmd.append('--save-images')

    print(f'\n📦 采集: scene={scene}  ep={episodes}  '
          f'goal=({goal_x:.2f},{goal_y:.2f})  max_steps={max_steps}')

    proc = subprocess.Popen(cmd, cwd=SCRIPT_DIR)
    proc.wait()
    if proc.returncode != 0:
        print(f'⚠️  collect_expert 异常退出 (code: {proc.returncode})')

# ==============================================================================
# 主流程
# ==============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Phase5 专家数据采集主控')
    parser.add_argument('--scene',       default='both',
                        choices=['easy', 'medium', 'both'])
    parser.add_argument('--episodes',    type=int, default=100)
    parser.add_argument('--skip-launch', action='store_true',
                        help='跳过节点启动（节点已手动启动时使用）')
    parser.add_argument('--save-images', action='store_true')
    parser.add_argument('--seed',        type=int, default=None)
    args = parser.parse_args()

    scenes = ['easy', 'medium'] if args.scene == 'both' else [args.scene]

    print('='*60)
    print('Phase5 Step3 - 专家数据采集')
    print(f'  场景: {scenes}  目标: {args.episodes} ep/场景')
    print('='*60)
    print(f'WS_ROOT  : {WS_ROOT}')

    if not args.skip_launch:
        print('\n⚠️  请确认 Gazebo 已在 DCV 终端启动：')
        print('    ign gazebo optimus_world.sdf')
        input('确认后按 Enter 继续...\n')
        launch_all_nodes()
    else:
        print('⏭️  跳过节点启动\n')

    try:
        for scene in scenes:
            print(f'\n{"="*60}')
            print(f'场景: {scene}')
            print('='*60)

            success_count = 0
            ep_index = 0
            while success_count < args.episodes:
                print(f'\n--- episode {ep_index} | 已成功={success_count}/{args.episodes} ---')

                goal_x, goal_y = generate_scene(scene, seed=None)  # 每次随机
                if goal_x is None:
                    print('❌ 场景生成失败，跳过本次')
                    ep_index += 1
                    continue
                
                collect_start = time.time()
                collect_scene(scene, 1, goal_x, goal_y,
                            save_images=args.save_images)

                report_path = os.path.join(
                    SCRIPT_DIR, '..', 'data',
                    f'collection_report_{scene}.json')
                try:
                    report_time = os.path.getmtime(report_path)
                    if report_time < collect_start:
                        print('⚠️  report是旧文件，本次采集失败，重新生成地图')
                    else:
                        with open(report_path) as f:
                            report = json.load(f)
                        if report.get('success_count', 0) > 0:
                            success_count += 1
                            print(f'✅ episode成功，总进度={success_count}/{args.episodes}')
                        else:
                            print('⚠️  episode失败，重新生成地图')
                except Exception:
                    print('⚠️  无法读取报告，跳过')

                print(f'🗑️  清理场景...')
                clear_scene()
                time.sleep(1.0)
                ep_index += 1

        print('\n' + '='*60)
        print(f'✅ {scene} 场景采集完成，共 {success_count} 条')
        print('='*60)

    except KeyboardInterrupt:
        print('\n⚠️  用户中断')
    finally:
        if not args.skip_launch:
            shutdown_all()


if __name__ == '__main__':
    main()
