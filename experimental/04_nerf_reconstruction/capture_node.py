#!/usr/bin/env python3
"""
capture_node.py
职责：订阅 /capture_trigger，每次触发时保存一帧图片 + 对应pose

订阅：
  /capture_trigger     (std_msgs/Bool)      — 来自teleop_bridge_phase4
  /rgbd_camera/image   (sensor_msgs/Image)  — 相机图像
  /model/vehicle_blue/odometry                (nav_msgs/Odometry)  — 车体位姿

输出目录结构：
  phase4/dataset/
    images/
      frame_r1_0001.png   (round1, 第1帧)
      frame_r1_0002.png
      ...
      frame_r2_0001.png   (round2)
    pose_log.json          (所有帧的位姿记录)

pose_log.json格式：
  [
    {
      "file_path": "images/frame_r1_0001.png",
      "round": 1,
      "frame_id": 1,
      "position": {"x": ..., "y": ..., "z": ...},
      "orientation": {"x": ..., "y": ..., "z": ..., "w": ...},
      "radius_from_origin": ...   ← 用于验证圆周质量
    },
    ...
  ]

使用方法：
  python3 capture_node.py --round 1
  python3 capture_node.py --round 2   # 切换轮次
  python3 capture_node.py --skip 3    # 每3帧取1帧（降采样）
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool
from sensor_msgs.msg import Image, CameraInfo
from nav_msgs.msg import Odometry
from cv_bridge import CvBridge
import cv2
import json
import os
import math
import argparse
import sys
from datetime import datetime


class CaptureNode(Node):
    def __init__(self, round_id=1, skip=1, output_dir='phase4/dataset'):
        super().__init__('capture_node')

        self.round_id   = round_id
        self.skip       = skip          # 每skip帧触发取1帧（1=不跳帧）
        self.output_dir = output_dir
        self.bridge     = CvBridge()

        # 状态
        self.latest_image    = None
        self.latest_pose     = None
        self.camera_info     = None
        self.frame_counter   = 0        # 触发总次数（含跳过的）
        self.saved_counter   = 0        # 实际保存帧数
        self.poses           = []       # 本次运行所有pose记录

        # 目录
        self.img_dir = os.path.join(output_dir, 'images')
        os.makedirs(self.img_dir, exist_ok=True)

        # 加载已有pose记录（追加模式）
        self.pose_log_path = os.path.join(output_dir, 'pose_log.json')
        if os.path.exists(self.pose_log_path):
            with open(self.pose_log_path, 'r') as f:
                self.poses = json.load(f)
            self.get_logger().info(f'📂 已加载 {len(self.poses)} 条历史pose记录')

        # 订阅
        self.create_subscription(Bool,       '/capture_trigger',        self.trigger_cb,   10)
        self.create_subscription(Image,      '/rgbd_camera/image',      self.image_cb,     10)
        self.create_subscription(Odometry,   '/model/vehicle_blue/odometry', self.odom_cb,      10)
        self.create_subscription(CameraInfo, '/rgbd_camera/camera_info',self.caminfo_cb,   10)

        self.get_logger().info(
            f'✅ capture_node 启动 | Round={round_id} | skip={skip} | 输出={output_dir}')
        self.get_logger().info('等待 /capture_trigger 信号...')

    def image_cb(self, msg):
        self.latest_image = msg

    def odom_cb(self, msg):
        self.latest_pose = msg.pose.pose

    def caminfo_cb(self, msg):
        if self.camera_info is None:
            self.camera_info = msg
            self.get_logger().info(
                f'📷 相机内参已获取: {msg.width}x{msg.height} '
                f'fx={msg.k[0]:.1f} fy={msg.k[4]:.1f}')

    def trigger_cb(self, msg):
        if not msg.data:
            return

        self.frame_counter += 1

        # 跳帧逻辑
        if self.frame_counter % self.skip != 0:
            return

        # 检查数据就绪
        if self.latest_image is None:
            self.get_logger().warn('触发但图像未就绪，跳过')
            return
        if self.latest_pose is None:
            self.get_logger().warn('触发但odom未就绪，跳过')
            return

        self.saved_counter += 1

        # 文件名：frame_r{round}_{frame:04d}.png
        fname = f'frame_r{self.round_id}_{self.saved_counter:04d}.png'
        fpath = os.path.join(self.img_dir, fname)

        # 保存图片
        try:
            cv_img = self.bridge.imgmsg_to_cv2(self.latest_image, 'bgr8')
            cv2.imwrite(fpath, cv_img)
        except Exception as e:
            self.get_logger().error(f'图片保存失败: {e}')
            return

        # 记录pose
        px = self.latest_pose.position.x
        py = self.latest_pose.position.y
        pz = self.latest_pose.position.z
        radius = math.sqrt(px**2 + py**2)

        record = {
            'file_path':          f'images/{fname}',
            'round':              self.round_id,
            'frame_id':           self.saved_counter,
            'position':           {'x': px, 'y': py, 'z': pz},
            'orientation': {
                'x': self.latest_pose.orientation.x,
                'y': self.latest_pose.orientation.y,
                'z': self.latest_pose.orientation.z,
                'w': self.latest_pose.orientation.w,
            },
            'radius_from_origin': round(radius, 4),  # 圆周质量验证用
        }
        self.poses.append(record)

        # 实时落盘（防止崩溃丢数据）
        with open(self.pose_log_path, 'w') as f:
            json.dump(self.poses, f, indent=2)

        self.get_logger().info(
            f'[R{self.round_id}] 保存 #{self.saved_counter}: {fname} | '
            f'pos=({px:.2f},{py:.2f}) r={radius:.2f}m')

    def on_shutdown(self):
        self.get_logger().info(
            f'\n✅ 采集结束 | Round={self.round_id} | 共保存 {self.saved_counter} 张')
        self.get_logger().info(f'   pose_log: {self.pose_log_path}')
        if self.camera_info:
            self.get_logger().info(
                f'   相机尺寸: {self.camera_info.width}x{self.camera_info.height}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--round',  type=int, default=1,
                        help='采集轮次编号 (1-4)')
    parser.add_argument('--skip',   type=int, default=2,
                        help='每N帧触发保存1帧，默认2（约200张/圈）')
    parser.add_argument('--output', type=str, default='phase4/dataset',
                        help='输出目录')
    # 兼容ros2 run方式：忽略ROS参数
    args, _ = parser.parse_known_args()

    rclpy.init()
    node = CaptureNode(round_id=args.round, skip=args.skip, output_dir=args.output)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.on_shutdown()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
