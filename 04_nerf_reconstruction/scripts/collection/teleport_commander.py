#!/usr/bin/env python3
"""
teleport_commander.py
职责：将蓝车瞬移到圆周各点，每点静止后发采集触发信号

数学公式：
  x = cx + R * cos(theta)
  y = cy + R * sin(theta)
  yaw = theta + pi（车头朝向圆心，相机朝左即朝圆心）

参数：
  --target_x   目标物体世界x坐标（默认0.0）
  --target_y   目标物体世界y坐标（默认0.0）
  --radius     采集半径（默认7.0m）
  --n_poses    采集点数（默认72，即每5度一张）
  --z          蓝车z高度（默认0.5，悬空避免陷地）
  --wait       每点等待时间秒（默认1.0）
  --world      Gazebo world名称（默认baylands_world）
  --round      采集轮次编号（默认1）
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String
import subprocess
import math
import time
import argparse
import json
import sys


class TeleportCommander(Node):
    def __init__(self, args):
        super().__init__('teleport_commander')

        # ── 参数 ──────────────────────────────────────────────────────────────
        self.target_x = args.target_x
        self.target_y = args.target_y
        self.radius   = args.radius
        self.n_poses  = args.n_poses
        self.z        = args.z
        self.wait     = args.wait
        self.world    = args.world
        self.round_id = args.round
        self.model    = args.model

        # ── 发布采集触发信号 ───────────────────────────────────────────────────
        # 同时发布pose信息给recorder（避免recorder依赖odom）
        self.trigger_pub = self.create_publisher(Bool,   '/capture_trigger',    10)
        self.pose_pub    = self.create_publisher(String, '/capture_gt_pose',    10)

        self.get_logger().info(
            f'🚀 TeleportCommander 启动\n'
            f'   目标: ({self.target_x}, {self.target_y})\n'
            f'   半径: {self.radius}m\n'
            f'   采集点数: {self.n_poses}（每{360/self.n_poses:.1f}度一张）\n'
            f'   每点等待: {self.wait}s\n'
            f'   World: {self.world}')

        # 延迟启动，给recorder准备时间
        self.timer = self.create_timer(2.0, self.start_sequence)
        self.started = False

    def teleport(self, x, y, z, yaw):
        """通过ign service将蓝车瞬移到指定位置"""
        qz = math.sin(yaw / 2.0)
        qw = math.cos(yaw / 2.0)

        cmd = (
            f'ign service -s /world/{self.world}/set_pose '
            f'--reqtype ignition.msgs.Pose '
            f'--reptype ignition.msgs.Boolean '
            f'--timeout 3000 '
            f'--req \'name: "{self.model}" '
            f'position: {{x: {x:.6f}, y: {y:.6f}, z: {z:.6f}}} '
            f'orientation: {{x: 0.0, y: 0.0, z: {qz:.6f}, w: {qw:.6f}}}\''
        )
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        return result.returncode == 0

    def start_sequence(self):
        if self.started:
            return
        self.started = True
        self.timer.cancel()

        self.get_logger().info('▶️  开始瞬移采集序列...')

        success_count = 0
        for i in range(self.n_poses):
            theta = 2.0 * math.pi * i / self.n_poses

            # 圆周坐标
            x = self.target_x + self.radius * math.cos(theta)
            y = self.target_y + self.radius * math.sin(theta)

            # 车头朝向：指向圆心方向的切线
            # 相机装在车左侧(yaw=+pi/2)，所以车头yaw = theta + pi
            yaw = theta + math.pi / 2.0

            # 1. 瞬移
            ok = self.teleport(x, y, self.z, yaw)
            if not ok:
                self.get_logger().warn(f'  ⚠️  位置{i+1} 瞬移失败，跳过')
                continue

            # 2. 等待渲染稳定
            time.sleep(self.wait)

            # 3. 发布GT pose给recorder（JSON格式）
            gt_pose = {
                'round':    self.round_id,
                'frame_id': i,
                'theta_deg': math.degrees(theta),
                'position': {
                    'x': float(x),
                    'y': float(y),
                    'z': float(self.z)
                },
                'orientation': {
                    'x': 0.0,
                    'y': 0.0,
                    'z': float(math.sin(yaw/2)),
                    'w': float(math.cos(yaw/2))
                },
                'radius_from_origin': float(self.radius)
            }
            pose_msg = String()
            pose_msg.data = json.dumps(gt_pose)
            self.pose_pub.publish(pose_msg)

            # 4. 发采集触发信号
            trigger = Bool()
            trigger.data = True
            self.trigger_pub.publish(trigger)

            success_count += 1
            self.get_logger().info(
                f'  [{i+1}/{self.n_poses}] 位置({x:.2f},{y:.2f}) '
                f'theta={math.degrees(theta):.1f}° ✅')

            # 5. 等待recorder保存完成
            time.sleep(0.3)

        self.get_logger().info(
            f'\n✅ 采集完成！成功{success_count}/{self.n_poses}个位置')
        self.get_logger().info('可以Ctrl+C退出')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--target_x', type=float, default=0.0)
    parser.add_argument('--target_y', type=float, default=0.0)
    parser.add_argument('--radius',   type=float, default=5.0)
    parser.add_argument('--n_poses',  type=int,   default=72)
    parser.add_argument('--z',        type=float, default=0.5,
                        help='蓝车z高度，避免陷地')
    parser.add_argument('--wait',     type=float, default=1.0,
                        help='每点瞬移后等待秒数')
    parser.add_argument('--world',    type=str,   default='baylands_world')
    parser.add_argument('--round',    type=int,   default=1)
    parser.add_argument('--model',    type=str,   default='vehicle_blue',
                        help='蓝车模型名称')
    args, _ = parser.parse_known_args()

    rclpy.init()
    node = TeleportCommander(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
