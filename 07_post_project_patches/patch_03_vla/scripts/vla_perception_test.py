#!/usr/bin/env python3
"""
vla_perception_test.py  （场景更新版）
=======================================
适配新场景：
  - 障碍物：SUV横停（体积大，深色，横向遮挡）
  - 目标：红色掀背车 Hatchback red
  - 距离重新标定：near<2m, mid=2-8m, far>8m
    （场景变大，机器人到目标约12m，需要更大的mid范围）
  - Prompt更新：描述SUV障碍特征，说明需要右转绕行

用法：
  export ANTHROPIC_API_KEY="your_key"
  python3 vla_perception_test.py

输出：
  终端打印JSON + 写入 vla_trace.jsonl
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import base64
import json
import re
import time
import os
import anthropic

# ==============================================================================
# Prompt（适配SUV障碍+红车目标新场景）
# ==============================================================================
SYSTEM_PROMPT = """You are the vision system of a wheeled robot.
The robot is inside a rectangular arena with orange/beige walls.
The GOAL is the red hatchback car (bright red, small passenger car).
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
  "recommended_action": "forward" | "turn-left" | "turn-right" | "stop",
  "reason": "one sentence explaining what you see and why"
}

Distance calibration for this large arena:
  near  = less than 2 meters
  mid   = 2 to 8 meters
  far   = more than 8 meters

The SUV obstacles are parked sideways blocking the path.
A gap of about 2.5 meters exists between the two SUVs.
The robot must turn RIGHT to find the gap and pass through.

passable_gaps: list only directions where robot can pass without hitting obstacles.
If path is fully blocked in one direction, do NOT include it in passable_gaps.
"""

USER_TEMPLATE = """Action history: {history}

Current camera image attached.
What obstacles and targets do you see? What should the robot do?"""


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


def log_trace(raw_text: str, parsed, note: str = ""):
    entry = {
        "timestamp": time.time(),
        "note": note,
        "raw": raw_text[:300],
        "parsed": parsed,
    }
    with open("vla_trace.jsonl", "a") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ==============================================================================
# 感知测试节点
# ==============================================================================
class VlaPerceptionTest(Node):
    def __init__(self):
        super().__init__('vla_perception_test')
        self.bridge = CvBridge()

        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            self.get_logger().error("❌ 未设置 ANTHROPIC_API_KEY")
            raise RuntimeError("Missing ANTHROPIC_API_KEY")
        self.claude = anthropic.Anthropic(api_key=api_key)
        self.model = "claude-haiku-4-5-20251001"

        self.last_img = None
        self.history = []
        self.test_count = 0
        self.is_processing = False

        self.create_subscription(
            Image, '/rgbd_camera/image', self._image_cb, 10)

        self.create_timer(3.0, self._timer_cb)

        self.get_logger().info(
            '✅ VLA感知测试节点已启动（新场景版）\n'
            '   场景: SUV横停障碍 + 红色目标车\n'
            '   距离标定: near<2m, mid=2-8m, far>8m\n'
            '   模型: claude-haiku-4-5 | 间隔: 3秒\n'
            '   机器人静止，纯感知验证\n'
            '   日志: vla_trace.jsonl'
        )

    def _image_cb(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        self.last_img = preprocess_image(frame)

    def _timer_cb(self):
        if self.is_processing or self.last_img is None:
            if self.last_img is None:
                self.get_logger().warn('⏳ 等待相机图像...')
            return
        self.is_processing = True
        self.test_count += 1
        self.get_logger().info(f'\n{"="*50}\n第 {self.test_count} 次感知测试')
        try:
            self._run_inference(self.last_img.copy())
        finally:
            self.is_processing = False

    def _run_inference(self, img):
        _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        img_b64 = base64.b64encode(buf).decode('utf-8')

        history_str = "\n".join(
            f"  Step {i+1}: {h['action']} → {h['reason']}"
            for i, h in enumerate(self.history)
        ) if self.history else "  (no actions yet, robot is stationary)"

        t0 = time.time()
        try:
            response = self.claude.messages.create(
                model=self.model,
                max_tokens=250,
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
                            "text": USER_TEMPLATE.format(history=history_str)
                        }
                    ]
                }]
            )
            elapsed = time.time() - t0
            raw_text = response.content[0].text.strip()

        except Exception as e:
            self.get_logger().error(f'API调用失败: {e}')
            log_trace("", None, note=f"API error: {e}")
            return

        parsed = parse_vla_json(raw_text)

        self.get_logger().info(
            f'\n  API延迟: {elapsed:.2f}s\n'
            f'  解析: {"✅ 成功" if parsed else "⚠️ 失败"}\n'
            f'  原始: {raw_text[:200]}'
        )

        if parsed:
            suv_ok     = "✅" if parsed.get("obstacles") else "❌ obstacles为空"
            target_ok  = "✅" if parsed.get("target_visible") else "❌"
            action_val = parsed.get("recommended_action")
            turn_ok    = "✅" if action_val == "turn-right" else f"❌ 实际={action_val}"

            self.get_logger().info(
                f'\n  ┌─ 场景理解 ──────────────────────────\n'
                f'  │ 目标可见:    {parsed.get("target_visible")}\n'
                f'  │ 目标方向:    {parsed.get("target_direction")}\n'
                f'  │ 目标距离:    {parsed.get("target_distance")}\n'
                f'  │ 障碍物:      {parsed.get("obstacles")}\n'
                f'  │ 可通行方向:  {parsed.get("passable_gaps")}\n'
                f'  │ 建议动作:    {parsed.get("recommended_action")}\n'
                f'  │ 理由:        {parsed.get("reason")}\n'
                f'  └─────────────────────────────────────\n'
                f'\n  ── 人工核对 ──────────────────────────\n'
                f'  │ SUV障碍识别？  {suv_ok}\n'
                f'  │ 红车可见？     {target_ok}\n'
                f'  │ 建议右转？     {turn_ok}\n'
                f'  └─────────────────────────────────────'
            )

            self.history.append({
                "action": parsed.get("recommended_action", "unknown"),
                "reason": parsed.get("reason", "")
            })
            if len(self.history) > 6:
                self.history.pop(0)

        log_trace(raw_text, parsed,
                  note=f"test_{self.test_count} | latency={elapsed:.2f}s")

        if self.test_count >= 10:
            self.get_logger().info(
                '\n' + '='*50 + '\n'
                '✅ 已完成10次感知测试，请评估：\n'
                '  1. SUV障碍识别率（obstacles非空）\n'
                '  2. 红车方向识别准确率\n'
                '  3. passable_gaps是否包含正确方向\n'
                '  4. recommended_action是否以turn-right为主\n'
                '准确率≥80% → 进入闭环控制测试\n'
                '准确率<80% → 调整Prompt后重测\n'
                + '='*50
            )


def main():
    rclpy.init()
    try:
        node = VlaPerceptionTest()
        rclpy.spin(node)
    except RuntimeError as e:
        print(f'节点初始化失败: {e}')
    except KeyboardInterrupt:
        print('\n测试结束，日志保存至 vla_trace.jsonl')
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
