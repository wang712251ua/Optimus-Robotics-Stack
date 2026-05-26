#!/usr/bin/env python3
"""
vla_commander.py  （P6补丁版）
================================
P6新增（基于第一轮闭环测试反馈）：
  - 增加 10Hz cmd_vel 持续发布定时器
    LLM 1Hz 决策 action，控制器 10Hz 持续发布对应速度
    机器人不再因为 API 间隙而停顿
  - 临时关闭"到达目标"自动停车判断
    第一轮目标是验证机器人能动、能穿过间隙
    稳定后再开启（搜索 TASK_DONE_ENABLED 恢复）
  - forward 速度 0.15→0.25，运动更明显
  - Watchdog 超时改为设置 current_action="stop"，而非直接发布

放置路径：src/optimus_controls/src/vla_commander.py
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import cv2
import base64
import json
import re
import time
import os
import threading
from collections import deque, Counter
import anthropic

# ==============================================================================
# Prompt
# ==============================================================================
SYSTEM_PROMPT = """You are the navigation brain of a wheeled robot.
The robot is inside a rectangular arena with orange/beige walls.
The GOAL is any RED colored object or vehicle in the scene.
If you see anything RED, treat it as the target — set target_visible=true.
Obstacles are dark-colored SUVs parked sideways (perpendicular to robot's path).

The arena is large: robot starts at one end, target red car is about 12 meters ahead.

Analyze the camera image and output ONLY valid JSON, no other text:
{
  "target_visible": true or false,
  "target_direction": "left" | "center" | "right" | "unknown",
  "target_distance": "near" | "mid" | "far" | "unknown",
  "obstacles": [
    {"side": "left" | "center" | "right", "distance": "near" | "mid" | "far", "type": "suv"}
  ],
  "passable_gaps": ["left", "center", "right"],
  "action": "forward" | "turn-left" | "turn-right" | "stop",
  "reason": "one sentence explaining what you see and why"
}

Distance calibration for this large arena:
  near  = less than 2 meters
  mid   = 2 to 8 meters
  far   = more than 8 meters

passable_gaps: list only directions where robot can pass without hitting obstacles.
If path is fully blocked in one direction, do NOT include it in passable_gaps.

Rules for action field (MUST follow strictly, no exceptions):
- If passable_gaps contains "center" AND no obstacle at center: action = "forward"
- If center is blocked and passable_gaps = ["right"] or ["center","right"]: action = "turn-right"
- If center is blocked and passable_gaps = ["left"] or ["center","left"]: action = "turn-left"
- If passable_gaps = ["left","right"] (no center): pick side closer to target_direction
- If target not visible: turn toward largest gap, do NOT output "forward" or "stop"
- CRITICAL: if any obstacle has side="center", action MUST NOT be "forward"
"""

USER_TEMPLATE = """Action history (last {n} steps):
{history}

Current image attached. What do you observe and what should the robot do next?"""

# ==============================================================================
# 动作→速度映射
# P6: forward 0.15→0.25，运动更明显
# ==============================================================================
ACTION_MAP = {
    "forward":     (0.20,  0.0),
    "turn-left":   (0.08,  0.20),  # 原来 (0.02, 0.35)
    "turn-right":  (0.08, -0.20),  # 线速度提高，角速度降低
    "stop":        (0.0,   0.0),
}
VALID_ACTIONS = set(ACTION_MAP.keys())

# P6: 临时关闭到达判断，第一轮只验证运动和穿越间隙
# 恢复时改为 True
TASK_DONE_ENABLED = False

# ==============================================================================
# 工具函数
# ==============================================================================
def parse_vla_json(raw_text: str):
    try:
        match = re.search(r'\{.*\}', raw_text, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        return None
    except Exception:
        return None


def preprocess_image(img):
    h, w = img.shape[:2]
    if w > 448:
        scale = 448 / w
        img = cv2.resize(img, (448, int(h * scale)))
    return img


def log_trace(raw_text: str, parsed, final_action: str, note: str = ""):
    entry = {
        "timestamp": time.time(),
        "note": note,
        "raw": raw_text[:300],
        "parsed": parsed,
        "final_action": final_action,
    }
    with open("vla_trace.jsonl", "a") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ==============================================================================
# VLA 指挥节点
# ==============================================================================
class VlaCommander(Node):
    def __init__(self):
        super().__init__('vla_commander')
        self.bridge = CvBridge()

        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            self.get_logger().error("❌ 未设置 ANTHROPIC_API_KEY")
            raise RuntimeError("Missing ANTHROPIC_API_KEY")
        self.claude = anthropic.Anthropic(api_key=api_key)
        self.model = "claude-haiku-4-5-20251001"

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(
            Image, '/rgbd_camera/image', self._image_cb, 10)

        self.last_img = None
        self.img_lock = threading.Lock()
        self.history = []
        self.action_vote_buf = deque(maxlen=3)
        self.is_processing = False
        self.task_done = False
        self.WATCHDOG_ENABLED = False   # 调试时关掉，确认原因后再开

        # P6: 当前持续执行的动作，由LLM每秒更新，控制器每0.1秒发布
        self.current_action = "stop"

        self.last_output_time = time.time()
        self.WATCHDOG_TIMEOUT = 2.2

        # LLM推理定时器：1Hz
        self.create_timer(0.5, self._timer_cb)

        # P6: cmd_vel持续发布定时器：10Hz
        self.create_timer(0.1, self._cmd_timer_cb)

        # Watchdog定时器：10Hz
        self.create_timer(0.1, self._watchdog_cb)

        self._publish_stop()
        self.get_logger().info(
            '✅ VLA指挥节点已启动\n'
            '   模型: claude-haiku-4-5 | 推理:1Hz | cmd_vel:10Hz | Watchdog:10Hz\n'
            f'   到达判断: {"开启" if TASK_DONE_ENABLED else "⚠️ 已临时关闭（测试模式）"}\n'
            '   日志: vla_trace.jsonl\n'
            '   ⚠️  确认 teleop_bridge 已关闭'
        )

    # ── 图像回调 ──────────────────────────────────────────────────────────────
    def _image_cb(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        with self.img_lock:
            self.last_img = preprocess_image(frame)

    # ── P6: 10Hz持续发布当前动作 ──────────────────────────────────────────────
    def _cmd_timer_cb(self):
        if self.task_done:
            self._publish_stop()
            return
        self._publish_action(self.current_action)

    # ── Watchdog ──────────────────────────────────────────────────────────────
    def _watchdog_cb(self):
        if self.task_done or not self.WATCHDOG_ENABLED:
            return
        elapsed = time.time() - self.last_output_time
        if elapsed > self.WATCHDOG_TIMEOUT:
            self.current_action = "stop"
            self.get_logger().warn(f'⚠️ Watchdog触发，停止 | elapsed={elapsed:.2f}s')  # 加日志

    # ── 推理定时器 ────────────────────────────────────────────────────────────
    def _timer_cb(self):
        if self.task_done or self.is_processing:
            return
        with self.img_lock:
            if self.last_img is None:
                self.get_logger().warn('⏳ 等待相机图像...')
                return
            img = self.last_img.copy()

        self.is_processing = True
        thread = threading.Thread(target=self._run_inference, args=(img,))
        thread.daemon = True
        thread.start()

    # ── 核心推理+执行 ─────────────────────────────────────────────────────────
    def _run_inference(self, img):
        # 编码图像
        _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        img_b64 = base64.b64encode(buf).decode('utf-8')

        # 构建历史
        if self.history:
            history_str = "\n".join(
                f"  Step {i+1}: {h['action']} → {h['reason']}"
                for i, h in enumerate(self.history)
            )
        else:
            history_str = "  (start, no actions yet)"

        # 调用 API
        try:
            t0 = time.time()
            response = self.claude.messages.create(
                model=self.model,
                max_tokens=200,
                system=SYSTEM_PROMPT,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": img_b64,
                            }
                        },
                        {
                            "type": "text",
                            "text": USER_TEMPLATE.format(
                                n=len(self.history),
                                history=history_str
                            )
                        }
                    ]
                }]
            )
            elapsed = time.time() - t0
            raw_text = response.content[0].text.strip()

        except Exception as e:
            self.get_logger().error(f'API调用失败: {e}')
            self.current_action = "stop"
            log_trace("", None, "stop", note=f"API error: {e}")
            self.is_processing = False
            return

        # 安全仲裁1：解析失败
        parsed = parse_vla_json(raw_text)
        if parsed is None:
            self.get_logger().warn(f'⚠️ JSON解析失败，停止 | {raw_text[:80]}')
            self.current_action = "stop"
            log_trace(raw_text, None, "stop", note="parse_failed")
            self.is_processing = False
            return

        # 安全仲裁2：到达目标（P6: 可由TASK_DONE_ENABLED控制开关）
        if TASK_DONE_ENABLED:
            if (parsed.get("target_distance") == "near" and
                    parsed.get("target_direction") == "center"):
                self.get_logger().info('🎯 到达目标！安全驻车')
                for _ in range(5):
                    self._publish_stop()
                    time.sleep(0.05)
                self.current_action = "stop"
                self.task_done = True
                log_trace(raw_text, parsed, "stop", note="task_done")
                self.is_processing = False
                return

        # 安全仲裁3：非法动作
        intent = parsed.get("action", "stop")
        if intent not in VALID_ACTIONS:
            self.get_logger().warn(f'⚠️ 非法动作"{intent}"，停止')
            self.current_action = "stop"
            log_trace(raw_text, parsed, "stop", note=f"invalid:{intent}")
            self.is_processing = False
            return

        # Majority Vote（stop一票否决）
        if intent == "stop":
            final_action = "stop"
            self.action_vote_buf.clear()
        else:
            self.action_vote_buf.append(intent)
            final_action = Counter(self.action_vote_buf).most_common(1)[0][0]

        # P6: 更新current_action，由10Hz定时器持续发布
        self.current_action = final_action
        self.last_output_time = time.time()

        # 更新历史
        self.history.append({
            "action": intent,
            "reason": parsed.get("reason", "")
        })
        if len(self.history) > 6:
            self.history.pop(0)

        # 打印
        self.get_logger().info(
            f'\n  延迟:{elapsed:.2f}s | intent:{intent} → voted:{final_action}\n'
            f'  目标:{parsed.get("target_direction")} {parsed.get("target_distance")}'
            f' | 障碍:{parsed.get("obstacles")}'
            f' | 间隙:{parsed.get("passable_gaps")}\n'
            f'  理由: {parsed.get("reason")}'
        )

        lin, ang = ACTION_MAP.get(final_action, (0.0, 0.0))
        log_trace(raw_text, parsed, final_action,
                  note=f"latency={elapsed:.2f}s | vel=({lin},{ang})")

        self.is_processing = False

    # ── 发布速度 ──────────────────────────────────────────────────────────────
    def _publish_action(self, action: str):
        lin, ang = ACTION_MAP.get(action, (0.0, 0.0))
        msg = Twist()
        msg.linear.x = lin
        msg.angular.z = ang
        self.cmd_pub.publish(msg)
        self.get_logger().info(
            f'  🚗 发布速度: linear_x={lin:.2f} angular_z={ang:.2f} | action={action}'
        )

    def _publish_stop(self):
        self.cmd_pub.publish(Twist())


# ==============================================================================
# 入口
# ==============================================================================
def main():
    rclpy.init()
    try:
        node = VlaCommander()
        rclpy.spin(node)
    except RuntimeError as e:
        print(f'节点初始化失败: {e}')
    except KeyboardInterrupt:
        print('\n已停止，日志保存至 vla_trace.jsonl')
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
