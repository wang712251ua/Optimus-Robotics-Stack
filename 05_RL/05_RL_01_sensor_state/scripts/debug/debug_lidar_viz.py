#!/usr/bin/env python3
"""
debug_lidar_viz.py
职责：订阅点云，可视化过滤过程，保存调试图

运行方法：
  source ~/Robotics/agi_robot_ws/install/setup.bash
  python3 debug_lidar_viz.py

输出：lidar_debug_frame_N.png（默认只保存3张后退出）

图例：
  灰点 = 所有原始点
  橙点 = 高度过滤后保留的点
  红点 = 高度+禁区过滤后的有效障碍物点（PPO看到的）
  蓝色虚线 = 禁区X边界
  绿色虚线 = 禁区Y边界
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2
import numpy as np
import matplotlib
matplotlib.use('Agg')   # 无显示器环境，不弹窗
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ── 与lidar_processor.py保持一致的参数 ──────────────────────────────────────
LIDAR_HEIGHT = 1.2
Z_MIN        = 0.05 - LIDAR_HEIGHT   # -0.95
Z_MAX        = 1.5  - LIDAR_HEIGHT   #  0.5

SELF_X_FRONT =  0.20
SELF_X_REAR  = -1.80
SELF_Y       =  0.7

MAX_RANGE    = 10.0
SAVE_FRAMES  = 3     # 保存几张后自动退出


class LidarVisualizer(Node):

    def __init__(self):
        super().__init__('lidar_visualizer')
        self.sub = self.create_subscription(
            PointCloud2, '/lidar/points', self.callback, 10)
        self.frame_count  = 0
        self.saved_count  = 0
        self.get_logger().info(
            f'📡 点云可视化节点启动 | 将保存{SAVE_FRAMES}张调试图后退出')

    def callback(self, msg):
        self.frame_count += 1

        # 每5帧处理一次，降低CPU占用
        if self.frame_count % 5 != 0:
            return

        # ── 点云解析（修复cast问题）────────────────────────────────────────
        try:
            point_list = list(pc2.read_points(
                msg, field_names=("x", "y", "z"), skip_nans=True))
            if len(point_list) == 0:
                return
            points = np.array(
                [[p[0], p[1], p[2]] for p in point_list], dtype=np.float32)
        except Exception as e:
            self.get_logger().warn(f'点云解析失败: {e}')
            return

        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]

        # ── 过滤层 ────────────────────────────────────────────────────────
        # 层1：高度过滤
        height_mask = (z > Z_MIN) & (z < Z_MAX)

        # 层2：禁区过滤
        self_mask = (
            (x > SELF_X_REAR)  &
            (x < SELF_X_FRONT) &
            (np.abs(y) < SELF_Y)
        )

        # 最终有效点
        valid_mask = height_mask & (~self_mask)

        # ── 统计 ──────────────────────────────────────────────────────────
        n_total   = len(points)
        n_height  = int(height_mask.sum())
        n_self    = int((height_mask & self_mask).sum())   # 被禁区过滤的点
        n_valid   = int(valid_mask.sum())

        self.get_logger().info(
            f'Frame{self.frame_count} | '
            f'总点数:{n_total} | '
            f'高度过滤后:{n_height} | '
            f'禁区剔除:{n_self} | '
            f'最终有效:{n_valid}'
        )

        # ── 绘图 ──────────────────────────────────────────────────────────
        fig, axes = plt.subplots(1, 2, figsize=(14, 7))
        fig.suptitle(
            f'LiDAR Debug | Frame {self.frame_count} | '
            f'总:{n_total} 高度过滤:{n_height} 禁区剔除:{n_self} 有效:{n_valid}',
            fontsize=11
        )

        # ── 左图：俯视图（X-Y平面）────────────────────────────────────────
        ax = axes[0]
        ax.set_title('俯视图 (X前-Y左)')

        # 灰色：所有原始点
        ax.scatter(y, x, s=1, c='gray', alpha=0.3, label=f'全部({n_total})')

        # 橙色：高度过滤后但在禁区内的点（自遮挡点）
        self_pts = points[height_mask & self_mask]
        if len(self_pts) > 0:
            ax.scatter(self_pts[:, 1], self_pts[:, 0],
                      s=8, c='orange', alpha=0.8,
                      label=f'禁区内自遮挡({n_self})')

        # 红色：最终有效障碍物点（PPO看到的）
        obs_pts = points[valid_mask]
        if len(obs_pts) > 0:
            ax.scatter(obs_pts[:, 1], obs_pts[:, 0],
                      s=8, c='red', alpha=0.9,
                      label=f'有效障碍({n_valid})')

        # 禁区矩形
        rect = patches.Rectangle(
            (SELF_X_REAR, -SELF_Y),             # 注意：matplotlib x轴=Y方向
            SELF_X_FRONT - SELF_X_REAR,
            SELF_Y * 2,
            linewidth=1.5, edgecolor='blue',
            facecolor='blue', alpha=0.1,
            label='禁区'
        )
        # 修正：俯视图横轴=y，纵轴=x
        rect2 = patches.Rectangle(
            (-SELF_Y, SELF_X_REAR),
            SELF_Y * 2,
            SELF_X_FRONT - SELF_X_REAR,
            linewidth=1.5, edgecolor='blue',
            facecolor='blue', alpha=0.1,
            label='禁区'
        )
        ax.add_patch(rect2)

        # 机器人位置标记
        ax.plot(0, 0, 'b^', markersize=10, label='雷达位置')
        ax.axhline(0, color='k', linewidth=0.5, alpha=0.3)
        ax.axvline(0, color='k', linewidth=0.5, alpha=0.3)

        ax.set_xlim(-3, 3)
        ax.set_ylim(-2, 8)
        ax.set_xlabel('Y（左+）m')
        ax.set_ylabel('X（前+）m')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

        # ── 右图：侧视图（X-Z平面）────────────────────────────────────────
        ax2 = axes[1]
        ax2.set_title('侧视图 (X前-Z高)，灰=全部 红=有效障碍')

        ax2.scatter(x, z, s=1, c='gray', alpha=0.3, label=f'全部({n_total})')
        if len(obs_pts) > 0:
            ax2.scatter(obs_pts[:, 0], obs_pts[:, 2],
                       s=8, c='red', alpha=0.9, label=f'有效({n_valid})')

        # Z过滤范围线
        ax2.axhline(Z_MIN, color='purple', linestyle='--',
                   label=f'Z_MIN={Z_MIN:.2f}m')
        ax2.axhline(Z_MAX, color='green', linestyle='--',
                   label=f'Z_MAX={Z_MAX:.2f}m')

        ax2.set_xlim(-2, 8)
        ax2.set_ylim(-1.5, 1.5)
        ax2.set_xlabel('X（前+）m')
        ax2.set_ylabel('Z（高+）m，雷达坐标系')
        ax2.legend(loc='upper right', fontsize=8)
        ax2.grid(True, alpha=0.3)

        # ── 保存 ──────────────────────────────────────────────────────────
        fname = f'lidar_debug_frame_{self.frame_count}.png'
        plt.tight_layout()
        plt.savefig(fname, dpi=120, bbox_inches='tight')
        plt.close()

        self.saved_count += 1
        self.get_logger().info(f'💾 已保存: {fname} ({self.saved_count}/{SAVE_FRAMES})')

        if self.saved_count >= SAVE_FRAMES:
            self.get_logger().info('✅ 完成，退出')
            raise SystemExit


def main():
    rclpy.init()
    try:
        rclpy.spin(LidarVisualizer())
    except SystemExit:
        pass
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
