#!/usr/bin/env python3
"""
check_camera_self.py
临时脚本：抓一帧RGB图和深度图，检查相机是否拍到自己，保存图片

运行方法：
  source ~/Robotics/agi_robot_ws/install/setup.bash
  python3 check_camera_self.py

输出：
  camera_rgb.png    RGB图
  camera_depth.png  深度图（伪彩色，近=红 远=蓝）
  终端打印深度统计
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import numpy as np
import cv2

class CameraCheck(Node):
    def __init__(self):
        super().__init__('camera_check')
        self.bridge  = CvBridge()
        self.rgb     = None
        self.depth   = None

        self.create_subscription(
            Image, '/rgbd_camera/image',       self.rgb_cb,   10)
        self.create_subscription(
            Image, '/rgbd_camera/depth_image', self.depth_cb, 10)

        self.get_logger().info('等待RGB和深度图...')

    def rgb_cb(self, msg):
        if self.rgb is None:
            self.rgb = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            self.get_logger().info('✅ RGB图已接收')
            self.try_save()

    def depth_cb(self, msg):
        if self.depth is None:
            self.depth = self.bridge.imgmsg_to_cv2(msg, '32FC1')
            self.get_logger().info('✅ 深度图已接收')
            self.try_save()

    def try_save(self):
        if self.rgb is None or self.depth is None:
            return

        # ── 保存RGB ──────────────────────────────────────────────────────────
        cv2.imwrite('camera_rgb.png', self.rgb)
        self.get_logger().info('💾 已保存 camera_rgb.png')

        # ── 深度图伪彩色保存 ──────────────────────────────────────────────────
        depth = self.depth.copy()
        valid = depth[np.isfinite(depth) & (depth > 0.01)]

        if valid.size > 0:
            # 归一化到0-255，近=红 远=蓝
            d_min = float(valid.min())
            d_max = float(valid.max())
            depth_norm = np.clip((depth - d_min) / (d_max - d_min + 1e-6), 0, 1)
            depth_uint8 = (depth_norm * 255).astype(np.uint8)
            depth_color = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_JET)
            # 无效像素涂黑
            invalid_mask = ~(np.isfinite(depth) & (depth > 0.01))
            depth_color[invalid_mask] = 0
            cv2.imwrite('camera_depth.png', depth_color)
            self.get_logger().info('💾 已保存 camera_depth.png')

            # ── 深度统计 ──────────────────────────────────────────────────────
            self.get_logger().info(
                f'\n深度图统计:\n'
                f'  最近距离: {d_min:.3f}m\n'
                f'  最远距离: {d_max:.3f}m\n'
                f'  平均距离: {float(valid.mean()):.3f}m\n'
                f'  有效像素: {valid.size}/{depth.size}'
            )

            # ── 自遮挡检查 ────────────────────────────────────────────────────
            self_mask = (depth > 0.01) & (depth < 0.5) & np.isfinite(depth)
            n_self = int(self_mask.sum())
            if n_self > 0:
                self.get_logger().warn(
                    f'⚠️  发现{n_self}个极近像素(<0.5m)，可能是车体自遮挡'
                )
            else:
                self.get_logger().info('✅ 无车体自遮挡（无<0.5m像素）')
        else:
            self.get_logger().warn('❌ 无有效深度数据')

        self.get_logger().info('✅ 完成，可以Ctrl+C退出')
        raise SystemExit


def main():
    rclpy.init()
    try:
        rclpy.spin(CameraCheck())
    except SystemExit:
        pass
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
