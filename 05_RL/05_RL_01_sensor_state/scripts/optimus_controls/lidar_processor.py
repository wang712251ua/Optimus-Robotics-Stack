#!/usr/bin/env python3
"""
lidar_processor.py  (最终融合版)
思路来源：Gemini 16线点云方案 + 本地ROS2/Ignition适配

核心设计：
  16线虚拟雷达 → PointCloud2 → Z轴高度过滤（直接过滤地面）→ 5扇区最小距离

相比LaserScan+深度图方案的优势：
  - 点云自带Z坐标，z_min/z_max直接切割地面和过高点，无需深度图
  - 16线覆盖垂直方向，消防栓(0.6m)/SUV/Truck全部可探测
  - 无跨节点依赖，完全独立

部署位置：
  ~/Robotics/agi_robot_ws/src/optimus_controls/src/lidar_processor.py

订阅：
  /lidar/points  (sensor_msgs/PointCloud2)  ← 16线雷达点云

发布：
  /perception/lidar_sectors  (std_msgs/Float32MultiArray)
  格式：[前, 右前, 左前, 右, 左] 5维，归一化[0,1]，1.0=无障碍

  /perception/collision_flag (std_msgs/Bool)
  对应 OptimusState.collision_proximity_flag

扇区定义（机器人坐标系，X-前 Y-左）：
  前     : -22.5° ~ +22.5°
  右前   : -67.5° ~ -22.5°
  左前   : +22.5° ~ +67.5°
  右     : -112.5° ~ -67.5°
  左     :  +67.5° ~ +112.5°

Z轴过滤（核心地面过滤逻辑）：
  z < Z_MIN (0.05m) → 地面反射，丢弃
  z > Z_MAX (1.5m)  → 过高（天花板/树梢），丢弃
  保留范围覆盖：消防栓(~0.6m) / SUV底盘(~0.3m) / Truck车身(~0.5m)

SDF配置（optimus_world.sdf，插入chassis link内）：
  见文件末尾注释

使用方法：
  ros2 run optimus_controls lidar_processor
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float32MultiArray, Bool
import sensor_msgs_py.point_cloud2 as pc2
import numpy as np

# ==============================================================================
# 配置参数
# ==============================================================================

MAX_RANGE        = 10.0   # 最大探测距离（米），与SDF max_range一致
DANGER_THRESHOLD = 1.0    # 碰撞预警阈值（米）

# Z轴过滤（直接替代深度图地面估算）
LIDAR_HEIGHT = 1.2
Z_MIN = 0.05 - LIDAR_HEIGHT   # 低于此高度视为地面，丢弃（米，雷达坐标系）
Z_MAX = 1.5  - LIDAR_HEIGHT    # 高于此高度丢弃（米）
               # 覆盖范围：消防栓0.6m / SUV底盘0.3m / Truck轮胎0.4m
SELF_X_FRONT =  0.20   # 车头方向禁区边界
SELF_X_REAR  = -1.80   # 车尾方向禁区边界（覆盖轮子后方）
SELF_Y       =  0.70   # 左右禁区边界（覆盖轮子外缘）

# 扇区角度边界（弧度，正=左，负=右）
SECTORS = {
    "front":       (-np.radians(22.5),  np.radians(22.5)),
    "right_front": (-np.radians(67.5), -np.radians(22.5)),
    "left_front":  ( np.radians(22.5),  np.radians(67.5)),
    "right":       (-np.radians(112.5),-np.radians(67.5)),
    "left":        ( np.radians(67.5),  np.radians(112.5)),
}
SECTOR_ORDER = ["front", "right_front", "left_front", "right", "left"]


# ==============================================================================
# LidarProcessorNode
# ==============================================================================

class LidarProcessorNode(Node):

    def __init__(self):
        super().__init__('lidar_processor')

        # 订阅16线雷达点云
        self.pc_sub = self.create_subscription(
            PointCloud2,
            '/lidar/points',
            self.pointcloud_callback,
            10
        )

        self.sectors_pub = self.create_publisher(
            Float32MultiArray, '/perception/lidar_sectors', 10)

        self.collision_pub = self.create_publisher(
            Bool, '/perception/collision_flag', 10)

        self._last_sectors = [1.0] * 5
        self._scan_count   = 0

        self.get_logger().info(
            '✅ LidarProcessorNode 已启动 (点云模式)\n'
            f'   /lidar/points → Z过滤[{Z_MIN},{Z_MAX}]m'
            f' → 5扇区 → /perception/lidar_sectors\n'
            f'   danger={DANGER_THRESHOLD}m | max={MAX_RANGE}m'
        )

    # ── 主回调 ────────────────────────────────────────────────────────────────

    def pointcloud_callback(self, msg: PointCloud2):
        """
        处理16线点云，提取5扇区最小距离
        核心步骤：
          1. 点云→numpy
          2. Z轴过滤（去地面和过高点）
          3. 极坐标计算
          4. 5扇区最小距离
          5. 归一化发布
        """

        # ── Step1：点云转numpy ────────────────────────────────────────────────
        try:
            point_list = list(pc2.read_points(
                msg, field_names=("x", "y", "z"), skip_nans=True))
            if len(point_list) == 0:
                self._publish([1.0] * 5, False)
                return
            points = np.array(
                [[p[0], p[1], p[2]] for p in point_list], dtype=np.float32)
        except Exception as e:
            self.get_logger().warn(f'点云解析失败: {e}')
            self._publish(self._last_sectors, False)
            return

        # 空点云：无障碍物（或传感器异常）
        if len(points) == 0:
            self._publish([1.0] * 5, False)
            return

        # ── Step2：双重过滤 ────────────────────────────────────────────────────
        x = points[:, 0]
        y = points[:, 1]
        z = points[:, 2]

        # 高度过滤：去地面和过高点
        height_mask = (z > Z_MIN) & (z < Z_MAX)

        # 车体禁区过滤：屏蔽车体和轮子产生的自遮挡点
        self_mask = (
            (x > SELF_X_REAR)  &
            (x < SELF_X_FRONT) &
            (np.abs(y) < SELF_Y)
        )

        # 有效点：满足高度 且 不在禁区内
        valid_mask = height_mask & (~self_mask)
        obs_points = points[valid_mask]

        if len(obs_points) == 0:
            self._publish([1.0] * 5, False)
            return

        # ── Step3：极坐标计算 ─────────────────────────────────────────────────
        x_obs = obs_points[:, 0]
        y_obs = obs_points[:, 1]
        dist  = np.sqrt(x_obs**2 + y_obs**2)
        angle = np.arctan2(y_obs, x_obs)

        in_range = dist <= MAX_RANGE
        dist     = dist[in_range]
        angle    = angle[in_range]

        # ── Step4：5扇区最小距离 ─────────────────────────────────────────────
        sectors_raw  = {}
        sectors_norm = []

        for name in SECTOR_ORDER:
            lo, hi     = SECTORS[name]
            sector_mask = (angle >= lo) & (angle < hi)

            if sector_mask.any():
                raw = float(np.min(dist[sector_mask]))
            else:
                raw = MAX_RANGE   # 该扇区无点：视为无障碍

            sectors_raw[name] = raw
            sectors_norm.append(
                float(np.clip(raw / MAX_RANGE, 0.0, 1.0))
            )

        self._last_sectors = sectors_norm

        # ── Step5：发布 ───────────────────────────────────────────────────────
        min_dist = min(sectors_raw.values())
        danger   = bool(min_dist < DANGER_THRESHOLD)
        self._publish(sectors_norm, danger)

        # ── 调试日志（每50帧）────────────────────────────────────────────────
        self._scan_count += 1
        labels = {"front":"fr", "right_front":"rf", "left_front":"lf", 
          "right":"ri", "left":"le"}
        if self._scan_count % 50 == 0:
            sector_str = ' | '.join([
                f'{labels[n]}={sectors_raw[n]:.2f}m'
                for n in SECTOR_ORDER
            ])
            n_valid = int(valid_mask.sum())
            self.get_logger().info(
                f'[#{self._scan_count}] {sector_str} | '
                f'min={min_dist:.2f}m danger={danger} | '
                f'有效点:{n_valid}/{len(points)}'
            )

    # ── 发布工具 ──────────────────────────────────────────────────────────────

    def _publish(self, sectors_norm: list, danger: bool):
        out_msg      = Float32MultiArray()
        out_msg.data = sectors_norm
        self.sectors_pub.publish(out_msg)

        flag_msg      = Bool()
        flag_msg.data = danger
        self.collision_pub.publish(flag_msg)

    def get_sectors(self) -> list:
        """供StateBuilder同进程调用"""
        return list(self._last_sectors)


# ==============================================================================
# 主程序
# ==============================================================================

def main():
    rclpy.init()
    node = LidarProcessorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()


# ==============================================================================
# SDF补丁（optimus_world.sdf，插入chassis link内，rgbd_camera sensor之后）
# ==============================================================================
#
#     <!-- ====== 16线激光雷达 ====== -->
#     <sensor name="lidar" type="gpu_lidar">
#       <pose>0.0 0.0 0.5 0 0 0</pose>
#       <!-- 与相机同高(z=0.5)，雷达坐标系z=0对应离地约1.0m -->
#       <lidar>
#         <scan>
#           <horizontal>
#             <samples>720</samples>
#             <min_angle>-3.14159</min_angle>
#             <max_angle>3.14159</max_angle>
#           </horizontal>
#           <vertical>
#             <samples>16</samples>
#             <min_angle>-0.2618</min_angle>  <!-- -15度 -->
#             <max_angle>0.2618</max_angle>   <!-- +15度 -->
#           </vertical>
#         </scan>
#         <range>
#           <min>0.2</min>
#           <max>10.0</max>
#         </range>
#         <noise>
#           <type>gaussian</type>
#           <mean>0.0</mean>
#           <stddev>0.01</stddev>
#         </noise>
#       </lidar>
#       <always_on>1</always_on>
#       <update_rate>10</update_rate>
#       <visualize>true</visualize>
#       <topic>lidar</topic>
#     </sensor>
#     <!-- ====== 16线激光雷达结束 ====== -->
#
# ROS bridge启动命令（追加到现有bridge）：
#   /lidar/points@sensor_msgs/msg/PointCloud2[ignition.msgs.PointCloudPacked
#
# 注意：Ignition Gazebo的gpu_lidar发布PointCloud2需要在bridge中指定：
#   ignition.msgs.PointCloudPacked → sensor_msgs/msg/PointCloud2
# ==============================================================================
