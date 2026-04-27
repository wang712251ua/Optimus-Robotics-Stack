#!/usr/bin/env python3
"""
snn_emergency_node.py
=====================
Phase 6.3: SNN-style emergency safety layer.

定位：
  SNN = safety fuse，不是控制器。
  它只监听 /optimus_state，判断是否应触发 emergency_stop。

输入：
  /optimus_state

输出：
  /safety/emergency_stop   std_msgs/Bool
  /safety/snn_risk         std_msgs/Float32
  /cmd_vel                 可选，仅 --active-stop 时发布零速度

注意：
  state.depth_sectors 来自 lidar_processor.py，已经归一化到 [0,1]。
  1.0 = 无障碍，0.1 ≈ 1m，0.2 ≈ 2m，因为 MAX_RANGE=10m。
"""

import argparse
import time

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float32
from geometry_msgs.msg import Twist
from optimus_interfaces.msg import OptimusState


class SNNEmergencyNode(Node):
    def __init__(self, active_stop: bool):
        super().__init__('snn_emergency_node')

        self.active_stop = active_stop

        # ============================================================
        # LIF / SNN-style parameters
        # ============================================================
        # membrane = decay * membrane + risk
        # if membrane >= threshold: spike emergency
        self.decay = 0.85
        self.threshold = 0.8 # 1.0
        self.reset_value = 0.2

        # emergency hold time after spike
        self.stop_hold_sec = 1.0
        self.last_spike_time = 0.0

        # ============================================================
        # Risk thresholds
        # ============================================================
        # depth_sectors are normalized by lidar_processor:
        #   sector_norm = raw_distance_m / MAX_RANGE
        #   MAX_RANGE = 10.0m
        #
        # Therefore:
        #   0.10 ≈ 1.0m
        #   0.20 ≈ 2.0m
        #
        # SNN uses warning distance for accumulation, not hard stop.
        self.warn_dist_norm = 0.30 # 0.20
        self.tactile_hit_threshold = 0.5

        self.membrane = 0.0
        self.latest_state = None
        self.latest_state_time = 0.0

        self.create_subscription(
            OptimusState,
            '/optimus_state',
            self.state_cb,
            10
        )

        self.emergency_pub = self.create_publisher(
            Bool,
            '/safety/emergency_stop',
            10
        )

        self.risk_pub = self.create_publisher(
            Float32,
            '/safety/snn_risk',
            10
        )

        self.cmd_pub = self.create_publisher(
            Twist,
            '/cmd_vel',
            10
        )

        # 20Hz safety monitor
        self.create_timer(0.05, self.timer_cb)

        self.get_logger().info(
            f'SNN Emergency Node started | '
            f'active_stop={self.active_stop} | '
            f'warn_dist_norm={self.warn_dist_norm}'
        )

    def state_cb(self, msg: OptimusState):
        self.latest_state = msg
        self.latest_state_time = time.time()

    def compute_risk(self, state: OptimusState) -> float:
        """
        Compute risk from normalized lidar sectors + tactile signal.

        Returns:
          risk >= 0
        """
        # ------------------------------------------------------------
        # 1. Lidar risk
        # ------------------------------------------------------------
        sectors = np.array(state.depth_sectors, dtype=np.float32)

        if sectors.size == 0:
            lidar_risk = 0.0
            min_sector = 1.0
        else:
            min_sector = float(np.min(sectors))

            # If min_sector < warn_dist_norm, risk increases.
            # Example:
            #   min_sector=0.20 -> risk=0
            #   min_sector=0.10 -> risk=0.5
            #   min_sector=0.00 -> risk=1.0
            lidar_risk = max(
                0.0,
                (self.warn_dist_norm - min_sector) / self.warn_dist_norm
            )

        # ------------------------------------------------------------
        # 2. Tactile risk
        # ------------------------------------------------------------
        tactile = np.array(state.tactile_embedding[:4], dtype=np.float32)
        tactile_hit = tactile.size > 0 and float(np.max(tactile)) > self.tactile_hit_threshold
        tactile_risk = 1.0 if tactile_hit else 0.0

        # ------------------------------------------------------------
        # 3. Speed-close risk
        # ------------------------------------------------------------
        if len(state.robot_state) > 0:
            linear_v = float(state.robot_state[0])
        else:
            linear_v = 0.0

        speed_risk = 0.5 if (linear_v > 0.15 and lidar_risk > 0.3) else 0.0

        # Weighted risk
        risk = 0.7 * lidar_risk + 1.2 * tactile_risk + speed_risk

        # Debug every now and then is handled in timer_cb
        return float(risk)

    def timer_cb(self):
        now = time.time()

        emergency_msg = Bool()
        risk_msg = Float32()

        # No recent state: do not trigger emergency; publish safe default.
        if self.latest_state is None or now - self.latest_state_time > 1.0:
            emergency_msg.data = False
            risk_msg.data = 0.0
            self.emergency_pub.publish(emergency_msg)
            self.risk_pub.publish(risk_msg)
            return

        risk = self.compute_risk(self.latest_state)

        # Leaky integrate-and-fire update
        self.membrane = self.decay * self.membrane + risk

        spike = False
        if self.membrane >= self.threshold:
            spike = True
            self.last_spike_time = now
            self.membrane = self.reset_value

        emergency_active = (now - self.last_spike_time) < self.stop_hold_sec

        emergency_msg.data = bool(emergency_active)
        risk_msg.data = float(self.membrane)

        self.emergency_pub.publish(emergency_msg)
        self.risk_pub.publish(risk_msg)

        if emergency_active and self.active_stop:
            self.publish_stop()

        if spike:
            self.get_logger().warn(
                f'SNN emergency spike | risk={risk:.2f} | '
                f'membrane_reset={self.membrane:.2f}'
            )

    def publish_stop(self):
        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = 0.0
        self.cmd_pub.publish(twist)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--active-stop',
        action='store_true',
        help='Publish zero /cmd_vel when emergency is active.'
    )
    args = parser.parse_args()

    rclpy.init()
    node = SNNEmergencyNode(active_stop=args.active_stop)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()