#!/usr/bin/env python3
"""
rl_master.py
============
RL阶段节点启动器（参考expert_master.py，去掉VLA节点）

功能：
  1. 确认Gazebo已启动
  2. 按顺序启动所有感知节点
  3. 用topic检测确认每个节点就绪（不靠固定sleep）
  4. 所有节点就绪后调用train_ppo.py开始训练
  5. 训练结束或中断时彻底清理所有进程

与expert_master.py的区别：
  ❌ 不启动 vla_grid_node（VLA已封存）
  ✅ 调用 train_ppo.py 而不是 collect_expert.py

运行方式：
  # DCV终端先启动Gazebo：
  ign gazebo optimus_world.sdf -s --headless-rendering &

  # 然后运行本脚本：
  python3 rl_master.py                        # Level1开始
  python3 rl_master.py --level 2              # Level2开始
  python3 rl_master.py --resume models/policy_L1_final.zip

  # 节点已手动启动时跳过节点启动：
  python3 rl_master.py --skip-launch
"""

import argparse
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

# ==============================================================================
# topic检测（与expert_master.py一致）
# ==============================================================================

def wait_for_topic(topic: str, timeout: float = 20.0) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = subprocess.run(['ros2', 'topic', 'list'],
                               capture_output=True, text=True, timeout=2.0)
            if topic in r.stdout:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False

# ==============================================================================
# 节点定义（去掉vla_grid_node）
# ==============================================================================

NODES = [
    (
        'ros_gz_bridge',
        [
            'ros2', 'run', 'ros_gz_bridge', 'parameter_bridge',
            '/model/vehicle_blue/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/model/vehicle_blue/odometry@nav_msgs/msg/Odometry[ignition.msgs.Odometry',
            '/lidar/points@sensor_msgs/msg/PointCloud2[ignition.msgs.PointCloudPacked',
            '/rgbd_camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/rgbd_camera/depth_image@sensor_msgs/msg/Image[gz.msgs.Image',
            '/world/diff_drive/pose/info@tf2_msgs/msg/TFMessage[ignition.msgs.Pose_V',
            '--ros-args', '-r', '/model/vehicle_blue/cmd_vel:=/cmd_vel',
        ],
        '/model/vehicle_blue/odometry',
        15.0,
    ),
    (
        'gz_yolo_perception',
        ['python3', os.path.join(WS_ROOT, SRC_DIR,
                                 'gz_yolo_perception_node_v2.py')],
        '/perception/yolo_3d_obstacles',
        15.0,
    ),
    # ❌ vla_grid_node 已移除（VLA封存）
    (
        'tactile_processor',
        ['python3', os.path.join(WS_ROOT, SRC_DIR, 'tactile_processor.py')],
        '/perception/tactile_embedding',
        20.0,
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
        '/optimus_state',
        20.0,
    ),
]

# ==============================================================================
# 进程管理
# ==============================================================================

_procs: list = []


def launch_node(name, cmd, ready_topic, timeout):
    print(f'  ▶ {name}...', end='', flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        cwd=WS_ROOT,
        start_new_session=True,
    )
    if wait_for_topic(ready_topic, timeout):
        print(f' ✅ (pid={proc.pid})')
        return proc
    else:
        print(f' ❌ 超时{timeout}s，未发现topic: {ready_topic}')
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
        shutdown_all()
        sys.exit(1)


def shutdown_all():
    print('\n🛑 清理所有节点...')
    for proc in reversed(_procs):
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    _procs.clear()
    print('✅ 清场完成')


def launch_all_nodes():
    print('\n=== 启动感知节点（RL阶段，无VLA）===')
    for name, cmd, ready_topic, timeout in NODES:
        proc = launch_node(name, cmd, ready_topic, timeout)
        _procs.append(proc)
    print(f'\n✅ 所有节点就绪（共{len(_procs)}个）\n')

# ==============================================================================
# 主流程
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description='RL阶段节点启动器')
    parser.add_argument('--level', type=int, default=0, choices=[0,1,2,3,11,99],
                        help='从哪个Level开始训练')
    parser.add_argument('--resume',      type=str, default=None,
                        help='断点续训模型路径（.zip）')
    parser.add_argument('--skip-launch', action='store_true',
                        help='跳过节点启动（节点已手动启动）')
    parser.add_argument('--eval', action='store_true',
                        help='只评估模型，不训练')
    parser.add_argument('--eval-model', type=str, default=None,
                        help='评估用模型路径(.zip)，--eval时必须指定')
    parser.add_argument('--eval-onnx-model', type=str, default=None,
                        help='评估用ONNX模型路径(.onnx)，--eval时可替代--eval-model')
    parser.add_argument('--eval-episodes', type=int, default=5,
                        help='评估episode数量')
    parser.add_argument('--eval-goal', type=str, default='near',
                        choices=['near', 'mid', 'far'],
                        help='评估目标位置')
    args = parser.parse_args()
    if args.eval and args.eval_model is None and args.eval_onnx_model is None:
        print('❌ --eval模式必须指定 --eval-model 或 --eval-onnx-model')
        sys.exit(1)

    if args.eval and args.eval_model is not None and args.eval_onnx_model is not None:
        print('❌ --eval-model 和 --eval-onnx-model 只能指定一个')
        sys.exit(1)

    print('='*60)
    print('Phase5 Step5 — RL训练启动器')
    print(f'  起始Level : {args.level}')
    print(f'  续训模型  : {args.resume or "无"}')
    print(f'  VLA       : 封存（不启动vla_grid_node）')
    print('='*60)

    if not args.skip_launch:
        print('\n⚠️  请确认Gazebo已在DCV终端启动：')
        print('    ign gazebo optimus_world.sdf -s --headless-rendering &')
        input('确认后按Enter继续...\n')
        launch_all_nodes()
    else:
        print('⏭️  跳过节点启动\n')

    # 构建train_ppo.py命令
    if args.eval:
        if args.eval_onnx_model is not None:
            train_cmd = [
                sys.executable,
                os.path.join(SCRIPT_DIR, 'test_policy_onnx.py'),
                '--onnx-model', args.eval_onnx_model,
                '--level',      str(args.level),
                '--episodes',   str(args.eval_episodes),
                '--goal',       args.eval_goal,
            ]
        else:
            train_cmd = [
                sys.executable,
                os.path.join(SCRIPT_DIR, 'test_policy.py'),
                '--model',    args.eval_model,
                '--level',    str(args.level),
                '--episodes', str(args.eval_episodes),
                '--goal',     args.eval_goal,
            ]
    else:
        train_cmd = [
            sys.executable,
            os.path.join(SCRIPT_DIR, 'train_ppo_batch.py'),
            '--level', str(args.level),
        ]
        if args.resume:
            train_cmd += ['--resume', args.resume]

    print(f'🚀 启动训练: {" ".join(train_cmd)}\n')

    try:
        proc = subprocess.Popen(train_cmd, cwd=SCRIPT_DIR)
        proc.wait()
        if proc.returncode != 0:
            print(f'⚠️  train_ppo.py异常退出（code={proc.returncode}）')
    except KeyboardInterrupt:
        print('\n⚠️  用户中断训练')
        try:
            proc.terminate()
        except Exception:
            pass
    finally:
        if not args.skip_launch:
            shutdown_all()


if __name__ == '__main__':
    main()
