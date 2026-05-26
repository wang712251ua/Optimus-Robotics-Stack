#!/usr/bin/env python3
"""
vla_snapshot.py  （更新版）
===========================
变更：
  - SYSTEM_PROMPT 完整同步自 vla_perception_test.py，确保决策一致
  - reason 改为三行显示，每行70字符
  - 标题去除特殊字符，修复问号显示问题
  - 底部背景条加高适配三行reason

三种布局（需手动重新spawn后运行一次）：
  场景1：挡住左+中，右侧有间隙 → 预期 turn-right
  场景2：挡住右+中，左侧有间隙 → 预期 turn-left
  场景3：挡住左+右，中间有间隙 → 预期 forward

用法：
  export ANTHROPIC_API_KEY="your_key"
  python3 vla_snapshot.py --scene 1 --label "left_center"
  python3 vla_snapshot.py --scene 2 --label "right_center"
  python3 vla_snapshot.py --scene 3 --label "left_right"
"""

import argparse
import os
import re
import json
import time
import base64
import cv2
import numpy as np
import anthropic

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image as RosImage

# ==============================================================================
# 参数
# ==============================================================================
parser = argparse.ArgumentParser()
parser.add_argument('--scene', type=int, required=True, choices=[1, 2, 3])
parser.add_argument('--label', type=str, required=True)
parser.add_argument('--mock', action='store_true')
args = parser.parse_args()

MOCK_RESULTS = {
    1: {"target_visible": True, "target_direction": "center", "target_distance": "mid",
        "obstacles": [{"side": "left", "distance": "near"}, {"side": "center", "distance": "near"}],
        "passable_gaps": ["right"], "recommended_action": "turn-right",
        "reason": "Mock: left and center blocked by SUV, right gap is clear toward target."},
    2: {"target_visible": True, "target_direction": "center", "target_distance": "mid",
        "obstacles": [{"side": "right", "distance": "near"}, {"side": "center", "distance": "near"}],
        "passable_gaps": ["left"], "recommended_action": "turn-left",
        "reason": "Mock: right and center blocked by SUV, left gap is clear toward target."},
    3: {"target_visible": True, "target_direction": "center", "target_distance": "mid",
        "obstacles": [{"side": "left", "distance": "near"}, {"side": "right", "distance": "near"}],
        "passable_gaps": ["center"], "recommended_action": "forward",
        "reason": "Mock: left and right blocked by SUV, center gap is clear, going forward."},
}

OUT_DIR = os.path.expanduser('~/Robotics/vla_snapshots')
os.makedirs(OUT_DIR, exist_ok=True)

# 标题去除箭头和加号，避免cv2显示问号
SCENE_TITLES = {
    1: 'Scene 1: Left-Center Blocked | Gap: Right | Expect: TURN-RIGHT',
    2: 'Scene 2: Right-Center Blocked | Gap: Left  | Expect: TURN-LEFT',
    3: 'Scene 3: Left-Right Blocked   | Gap: Center| Expect: FORWARD',
}

# ==============================================================================
# SYSTEM_PROMPT（完整同步自 vla_perception_test.py）
# ==============================================================================
SYSTEM_PROMPT = """You are a robot perception system.
In this scene, obstacles are large dark-colored vehicles.
The target is the red vehicle.

Divide the camera image into three equal vertical thirds: left, center, right.
A third is occupied if an obstacle is present or extends into it.
A third is a gap if it contains no obstacle.

Distance: near = less than 2m, mid = 2-8m, far = more than 8m.

Output ONLY valid JSON:
{
  "target_visible": true or false,
  "target_direction": "left" | "center" | "right" | "unknown",
  "target_distance": "near" | "mid" | "far" | "unknown",
  "obstacles": [
    {"side": "left" | "center" | "right", "distance": "near" | "mid" | "far"}
  ],
  "passable_gaps": ["left", "center", "right"],
  "recommended_action": "forward" | "turn-left" | "turn-right" | "stop",
  "reason": "one sentence"
}

passable_gaps lists only the gap thirds.

If no obstacles: move toward target_direction.
If obstacles exist: choose direction from passable_gaps closest to target_direction.
If all thirds occupied: turn-right to escape.
"""

# ==============================================================================
# 相机节点
# ==============================================================================
class CameraNode(Node):
    def __init__(self):
        super().__init__('vla_snapshot_cam')
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        self._latest_frame = None
        self.create_subscription(
            RosImage, '/rgbd_camera/image', self._cb, qos)

    def _cb(self, msg):
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        channels = int(len(msg.data) / (msg.height * msg.width))
        self._latest_frame = arr.reshape(msg.height, msg.width, channels)

    def get_frame(self, timeout=5.0):
        t0 = time.time()
        while self._latest_frame is None:
            rclpy.spin_once(self, timeout_sec=0.1)
            if time.time() - t0 > timeout:
                raise RuntimeError('相机超时，未收到图像')
        rclpy.spin_once(self, timeout_sec=0.1)
        return self._latest_frame.copy()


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


def put_text_with_shadow(img, text, pos, scale=0.52, thickness=1,
                          color=(255, 255, 255), shadow=(0, 0, 0)):
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, text, (pos[0]+1, pos[1]+1),
                font, scale, shadow, thickness+1, cv2.LINE_AA)
    cv2.putText(img, text, pos,
                font, scale, color, thickness, cv2.LINE_AA)


def overlay_results(frame_bgr, parsed, raw_text, scene_title, elapsed):
    h, w = frame_bgr.shape[:2]

    # 顶部半透明背景
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (0, 0), (w, 130), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame_bgr, 0.45, 0, frame_bgr)

    # 底部半透明背景（三行reason，高度加到90）
    overlay2 = frame_bgr.copy()
    cv2.rectangle(overlay2, (0, h-90), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay2, 0.55, frame_bgr, 0.45, 0, frame_bgr)

    if parsed is None:
        put_text_with_shadow(frame_bgr, 'LLM Parse Failed', (10, 30),
                             color=(0, 0, 255))
        return frame_bgr

    GREEN  = (80, 220, 80)
    RED    = (80, 80, 255)
    YELLOW = (80, 220, 220)
    WHITE  = (255, 255, 255)
    CYAN   = (220, 220, 80)

    # 场景标题
    put_text_with_shadow(frame_bgr, scene_title, (10, 22),
                         scale=0.48, color=CYAN)

    # 目标信息
    tv  = parsed.get('target_visible', False)
    td  = parsed.get('target_direction', 'unknown')
    tdi = parsed.get('target_distance', 'unknown')
    target_color = GREEN if tv else RED
    put_text_with_shadow(frame_bgr,
        f'Target: {"VISIBLE" if tv else "NOT VISIBLE"}  Dir:{td}  Dist:{tdi}',
        (10, 50), color=target_color)

    # 障碍物
    obs = parsed.get('obstacles', [])
    obs_str = '  '.join(
        [f'{o["side"].upper()}({o["distance"]})' for o in obs]
    ) if obs else 'NONE'
    put_text_with_shadow(frame_bgr,
        f'Obstacles: {obs_str}',
        (10, 76), color=YELLOW)

    # 可通行方向
    gaps = parsed.get('passable_gaps', [])
    gaps_str = ' | '.join([g.upper() for g in gaps]) if gaps else 'NONE'
    put_text_with_shadow(frame_bgr,
        f'Passable:  {gaps_str}',
        (10, 100), color=WHITE)

    # 决策动作（右上角大字）
    action = parsed.get('recommended_action', 'unknown').upper()
    action_colors = {
        'FORWARD':     GREEN,
        'TURN-LEFT':   CYAN,
        'TURN-RIGHT':  CYAN,
        'STOP':        RED,
    }
    action_color = action_colors.get(action, WHITE)
    put_text_with_shadow(frame_bgr, f'ACTION: {action}',
                        (w-260, 50), scale=0.58,
                        thickness=2, color=action_color)

    # API延迟
    put_text_with_shadow(frame_bgr, f'API: {elapsed:.2f}s',
                         (w-130, 22), scale=0.45, color=WHITE)

    # reason三行显示
    reason = parsed.get('reason', raw_text[:100])
    # 按70字符切三行
    line1 = reason[:70]
    line2 = reason[70:140] if len(reason) > 70 else ''
    line3 = reason[140:210] if len(reason) > 140 else ''

    put_text_with_shadow(frame_bgr, f'Reason: {line1}',
                         (10, h-65), scale=0.44, color=WHITE)
    if line2:
        put_text_with_shadow(frame_bgr, f'        {line2}',
                             (10, h-42), scale=0.44, color=WHITE)
    if line3:
        put_text_with_shadow(frame_bgr, f'        {line3}',
                             (10, h-19), scale=0.44, color=WHITE)

    return frame_bgr


# ==============================================================================
# 主流程
# ==============================================================================
def main():
    api_key = os.environ.get('ANTHROPIC_API_KEY', '')
    if not api_key and not args.mock:
        raise RuntimeError('未设置 ANTHROPIC_API_KEY')
    claude = anthropic.Anthropic(api_key=api_key) if not args.mock else None

    rclpy.init()
    cam = CameraNode()

    try:
        print(f'\n  场景{args.scene}：{SCENE_TITLES[args.scene]}')
        print('  获取相机图像...')

        raw_frame = cam.get_frame()

        if raw_frame.shape[2] == 4:
            frame_bgr = cv2.cvtColor(raw_frame[:, :, :3], cv2.COLOR_RGB2BGR)
        else:
            frame_bgr = cv2.cvtColor(raw_frame, cv2.COLOR_RGB2BGR)

        small = preprocess_image(frame_bgr.copy())
        _, buf = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        img_b64 = base64.b64encode(buf).decode('utf-8')

        if args.mock:
            print('  [MOCK模式] 使用人工设置结果，不调用API')
            elapsed = 0.0
            parsed = MOCK_RESULTS[args.scene]
            raw_text = json.dumps(parsed)
        else:
            print('  调用 Claude 分析...')
            t0 = time.time()
            response = claude.messages.create(
                model='claude-haiku-4-5-20251001',
                max_tokens=250,
                system=SYSTEM_PROMPT,
                messages=[{
                    'role': 'user',
                    'content': [
                        {
                            'type': 'image',
                            'source': {
                                'type': 'base64',
                                'media_type': 'image/jpeg',
                                'data': img_b64,
                            }
                        },
                        {
                            'type': 'text',
                            'text': 'Analyze this robot camera image and output JSON.'
                        }
                    ]
                }]
            )
            elapsed = time.time() - t0
            raw_text = response.content[0].text.strip()
            parsed = parse_vla_json(raw_text)

        print(f'  API延迟: {elapsed:.2f}s')
        print(f'  解析: {"成功" if parsed else "失败"}')
        if parsed:
            print(f'  目标: visible={parsed.get("target_visible")} '
                  f'dir={parsed.get("target_direction")} '
                  f'dist={parsed.get("target_distance")}')
            print(f'  障碍: {parsed.get("obstacles")}')
            print(f'  间隙: {parsed.get("passable_gaps")}')
            print(f'  决策: {parsed.get("recommended_action")}')
            print(f'  理由: {parsed.get("reason")}')

        result_frame = overlay_results(
            frame_bgr.copy(), parsed, raw_text,
            SCENE_TITLES[args.scene], elapsed
        )

        fname = os.path.join(OUT_DIR, f'scene_{args.scene}_{args.label}.jpg')
        cv2.imwrite(fname, result_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f'\n  已保存: {fname}')

        fname_raw = os.path.join(OUT_DIR,
                                  f'scene_{args.scene}_{args.label}_raw.jpg')
        cv2.imwrite(fname_raw, frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f'  原始图: {fname_raw}')

    finally:
        cam.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
