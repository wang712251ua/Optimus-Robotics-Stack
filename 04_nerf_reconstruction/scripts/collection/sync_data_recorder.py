#!/usr/bin/env python3
"""
sync_data_recorder.py
职责：接收commander发来的GT pose和触发信号，保存图片和pose_log.json

关键设计：
  - 位姿来自commander的数学计算（GT坐标），不用odom
  - 触发后等待最新图像帧，确保不用旧帧
  - 兼容现有pose_to_nerf.py格式

参数：
  --output   输出目录（默认phase4/dataset）
  --round    采集轮次（默认1，会被commander的pose覆盖）
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import json
import os
import argparse
from datetime import datetime


class SyncDataRecorder(Node):
    def __init__(self, output_dir='phase4/dataset'):
        super().__init__('sync_data_recorder')

        self.output_dir = output_dir
        self.img_dir    = os.path.join(output_dir, 'images')
        self.log_file   = os.path.join(output_dir, 'pose_log.json')
        os.makedirs(self.img_dir, exist_ok=True)

        # 加载已有记录
        self.poses = []
        if os.path.exists(self.log_file):
            with open(self.log_file) as f:
                self.poses = json.load(f)
            self.get_logger().info(f'已加载{len(self.poses)}条历史记录')

        self.bridge       = CvBridge()
        self.latest_img   = None
        self.latest_gt    = None   # 最新GT pose（来自commander）
        self.saved_count  = len(self.poses)
        self.img_updated  = False  # 标记图像是否已更新

        # 订阅
        self.create_subscription(
            Image,  '/rgbd_camera/image',   self.img_cb,     10)
        self.create_subscription(
            Bool,   '/capture_trigger',     self.trigger_cb, 10)
        self.create_subscription(
            String, '/capture_gt_pose',     self.pose_cb,    10)

        self.get_logger().info(
            f'✅ SyncDataRecorder 启动\n'
            f'   输出目录: {output_dir}\n'
            f'   等待触发信号...')

    def img_cb(self, msg):
        try:
            self.latest_img  = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            self.img_updated = True
        except Exception as e:
            self.get_logger().warn(f'图像转换失败: {e}')

    def pose_cb(self, msg):
        """接收commander发来的GT pose"""
        try:
            self.latest_gt = json.loads(msg.data)
        except Exception as e:
            self.get_logger().warn(f'GT pose解析失败: {e}')

    def trigger_cb(self, msg):
        if not msg.data:
            return
        if self.latest_img is None:
            self.get_logger().warn('触发但图像未就绪，跳过')
            return
        if self.latest_gt is None:
            self.get_logger().warn('触发但GT pose未就绪，跳过')
            return

        # 保存图片
        round_id = self.latest_gt.get('round', 1)
        fname    = f"frame_r{round_id}_{self.saved_count:04d}.png"
        fpath    = os.path.join(self.img_dir, fname)

        try:
            cv2.imwrite(fpath, self.latest_img)
        except Exception as e:
            self.get_logger().error(f'图片保存失败: {e}')
            return

        # 记录pose（使用GT坐标，不用odom）
        record = {
            'file_path':          f'images/{fname}',
            'round':              round_id,
            'frame_id':           self.saved_count,
            'theta_deg':          self.latest_gt.get('theta_deg', 0),
            'position':           self.latest_gt['position'],
            'orientation':        self.latest_gt['orientation'],
            'radius_from_origin': self.latest_gt.get('radius_from_origin', 5.0),
            '_source':            'GT_teleport'  # 标记为GT坐标
        }
        self.poses.append(record)

        # 实时落盘
        with open(self.log_file, 'w') as f:
            json.dump(self.poses, f, indent=2)

        self.saved_count += 1
        pos = self.latest_gt['position']
        self.get_logger().info(
            f'📸 [{self.saved_count}] {fname} | '
            f'GT({pos["x"]:.2f},{pos["y"]:.2f}) | '
            f'theta={self.latest_gt.get("theta_deg",0):.1f}°')

        # 重置更新标记
        self.img_updated = False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='phase4/dataset',
                        help='输出目录')
    args, _ = parser.parse_known_args()

    rclpy.init()
    node = SyncDataRecorder(output_dir=args.output)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info(f'\n停止，共保存{node.saved_count}张')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
