#!/usr/bin/env python3
"""
tactile_processor.py
====================
Step 0.2 — 四向虚拟触觉保险杠处理器

运行方法（唯一入口）：
  python3 tactile_processor.py

  本脚本自动启动 ros_gz_bridge，无需手动运行 bridge 命令。

【模块定位（宪法对齐）】
  纯信号处理层，无可训练参数。
  输出 tactile_embedding 属于 State S 的 A 类字段（Observation Fields），
  可进入 RL / IL 训练。

发布格式（16维，冻结）：
  /perception/tactile_embedding [Float32MultiArray]
  [front, rear, left, right, 0×12]
  tactile_embedding[0] = front_contact  (0.0 or 1.0)
  tactile_embedding[1] = rear_contact
  tactile_embedding[2] = left_contact
  tactile_embedding[3] = right_contact
  tactile_embedding[4:16] = 0.0  (Phase6预留)
"""

import subprocess
import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
from ros_gz_interfaces.msg import Contacts
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import numpy as np
from collections import deque


# ── 定数（不允许在运行时修改） ────────────────────────────────────────────
EMBEDDING_DIM   = 16    # 冻结，与 OptimusState.msg 对齐
CONFIRM_FRAMES  = 3     # 连续N帧有接触才判定为 Hit（静止误触发时改为5）
PUBLISH_RATE_HZ = 10.0  # 与其他传感器对齐
CONTACT_TIMEOUT = 0.5

# Ignition contact sensor 强制使用完整路径，无法通过 <topic> 标签自定义
_IGN_BASE = "/world/diff_drive/model/vehicle_blue/link"
TOPIC_MAP = {
    "front": f"{_IGN_BASE}/bumper_front/sensor/tactile_front/contact",
    "rear":  f"{_IGN_BASE}/bumper_rear/sensor/tactile_rear/contact",
    "left":  f"{_IGN_BASE}/bumper_left/sensor/tactile_left/contact",
    "right": f"{_IGN_BASE}/bumper_right/sensor/tactile_right/contact",
}

PUBLISH_TOPIC = "/perception/tactile_embedding"

# bridge 映射规则：完整 Ignition topic → ROS2（同名，无重映射）
_CONTACT_BRIDGE_TYPE = "ros_gz_interfaces/msg/Contacts[ignition.msgs.Contacts"
BRIDGE_TOPICS = [
    f"{topic}@{_CONTACT_BRIDGE_TYPE}"
    for topic in TOPIC_MAP.values()
]
# ─────────────────────────────────────────────────────────────────────────


def start_bridge() -> subprocess.Popen:
    """
    启动 ros_gz_bridge，桥接四个 contact topic。
    返回 Popen 对象，节点退出时会自动终止。
    """
    cmd = ["ros2", "run", "ros_gz_bridge", "parameter_bridge"] + BRIDGE_TOPICS
    print("[TactileProcessor] 启动 bridge...")
    print("  " + " \\\n  ".join(cmd))
    proc = subprocess.Popen(cmd)
    time.sleep(3.0)  # 等待 bridge 初始化
    return proc


class TactileProcessor(Node):
    """
    三帧时间滤波触觉处理器。

    滑动窗口逻辑：
      - 收到 Contacts 消息 → push True/False 进窗口
      - 窗口内全为 True → Hit（1.0），否则 0.0

    定时器作用：
      - 无碰撞时四个 topic 无消息，定时器保证持续发布全零
      - StateBuilder 依赖此信号，不能断流
    """

    def __init__(self):
        super().__init__("tactile_processor")

        # 每个方向的滑动确认窗口，初始全 False
        self._windows: dict[str, deque] = {
            d: deque([False] * CONFIRM_FRAMES, maxlen=CONFIRM_FRAMES)
            for d in TOPIC_MAP.keys()
        }

        # 发布者
        self._pub = self.create_publisher(Float32MultiArray, PUBLISH_TOPIC, 10)

        # 订阅四个 contact topic
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5
        )
        for direction, topic in TOPIC_MAP.items():
            self.create_subscription(
                Contacts,
                topic,
                self._make_callback(direction),
                qos
            )

        # 定时发布（10Hz）——静止时维持全零，保证 StateBuilder 信号不断流
        self._timer = self.create_timer(1.0 / PUBLISH_RATE_HZ, self._publish_embedding)

        self._last_contact_time: dict[str, float] = {d: 0.0 for d in TOPIC_MAP.keys()}

        self.get_logger().info(
            f"TactileProcessor ready | "
            f"confirm_frames={CONFIRM_FRAMES} | "
            f"→ {PUBLISH_TOPIC} @ {PUBLISH_RATE_HZ}Hz"
        )

    def _make_callback(self, direction: str):
        """回调工厂，避免 for 循环 lambda 闭包陷阱。"""
        def _callback(msg: Contacts):
            has_contact = len(msg.contacts) > 0
            if has_contact:
                self._last_contact_time[direction] = time.time()
            self._windows[direction].append(has_contact)
        return _callback

    def _publish_embedding(self):
        now = time.time()
        embedding = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        for i, direction in enumerate(TOPIC_MAP.keys()):
            if now - self._last_contact_time[direction] > CONTACT_TIMEOUT:
                self._windows[direction] = deque(
                    [False] * CONFIRM_FRAMES, maxlen=CONFIRM_FRAMES)
            embedding[i] = 1.0 if all(self._windows[direction]) else 0.0
        msg = Float32MultiArray()
        msg.data = embedding.tolist()
        self._pub.publish(msg)


def main(args=None):
    bridge_proc = start_bridge()
    rclpy.init(args=args)
    node = TactileProcessor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        bridge_proc.terminate()
        print("[TactileProcessor] bridge 已终止")


if __name__ == "__main__":
    main()