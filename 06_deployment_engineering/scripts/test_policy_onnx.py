#!/usr/bin/env python3
"""
test_policy_onnx.py
===================
Phase 6 ONNX evaluation script.

This mirrors test_policy.py but replaces:
  SB3 PPO.load + model.predict
with:
  onnxruntime InferenceSession + sess.run

Important:
  ONNX output is normalized action in [-1, 1].
  Do NOT multiply by velocity scale here.
  GazeboEnv.step(action) already applies:
    linear_x  = action[0] * MAX_LINEAR_VEL
    angular_z = action[1] * MAX_ANGULAR_VEL
"""

import os
import cv2
import numpy as np
import random
import argparse
import onnxruntime as ort

from gazebo_env import GazeboEnv

parser = argparse.ArgumentParser()
parser.add_argument('--onnx-model', type=str, required=True)
parser.add_argument('--level',      type=int, default=99)
parser.add_argument('--episodes',   type=int, default=5)
parser.add_argument('--goal',       type=str, default='near',
                    choices=['near', 'mid', 'far'])
args = parser.parse_args()

ONNX_PATH = args.onnx_model
LEVEL     = args.level
EPISODES  = args.episodes

if not os.path.exists(ONNX_PATH):
    raise FileNotFoundError(f'ONNX model not found: {ONNX_PATH}')

# 图片保存目录：和原 test_policy.py 分开，避免覆盖
IMG_DIR = os.path.expanduser('~/Robotics/demo_frames_onnx')
os.makedirs(IMG_DIR, exist_ok=True)

# ── Camera node: copied from test_policy.py ─────────────────────────────────
import rclpy
from sensor_msgs.msg import Image as RosImage
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

class CameraNode(Node):
    def __init__(self):
        super().__init__('camera_node_onnx')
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

    def get_frame(self):
        rclpy.spin_once(self, timeout_sec=0.0)
        return self._latest_frame


# ── ROS / camera init ───────────────────────────────────────────────────────
if not rclpy.ok():
    rclpy.init()
cam = CameraNode()

# ── Env init: keep the same orchestration path as test_policy.py ────────────
group_order = ''.join(random.choices(['A', 'B', 'C'], k=3))
env = GazeboEnv(
    level=LEVEL,
    collision_phase=2,
    corridor_group_order=group_order,
    corridor_goal_pos=args.goal,
)

# ── ONNX Runtime init ───────────────────────────────────────────────────────
sess = ort.InferenceSession(
    ONNX_PATH,
    providers=['CPUExecutionProvider']
)

input_name = sess.get_inputs()[0].name
output_name = sess.get_outputs()[0].name

print(f'✅ ONNX model loaded: {ONNX_PATH}')
print(f'   input:  {input_name}')
print(f'   output: {output_name}')
print(f'   level={LEVEL} episodes={EPISODES} goal={args.goal}')

frame_count = 0

try:
    for ep in range(EPISODES):
        env._corridor_group_order = ''.join(random.choices(['A', 'B', 'C'], k=3))
        obs, _ = env.reset()
        done = False
        step = 0
        info = {
            'done_success': False,
            'done_collision': False,
            'done_timeout': False,
        }

        while not done:
            obs_input = obs.astype(np.float32).reshape(1, -1)
            action = sess.run([output_name], {input_name: obs_input})[0][0]

            # Safety clamp only. Do not velocity-scale here.
            action = np.clip(action, -1.0, 1.0).astype(np.float32)

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step += 1

            # 获取摄像头图片
            frame = cam.get_frame()
            if frame is None:
                continue

            # 转BGR
            if frame.shape[2] == 3:
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            else:
                frame_bgr = frame[:, :, :3]
                frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_RGB2BGR)

            # 叠加文字
            linear_v  = float(obs[72]) * 0.5
            angular_v = float(obs[74]) * 1.0
            dist_m    = float(obs[69]) * 50.0
            status    = 'SUCCESS' if info['done_success'] else \
                        'COLLISION' if info['done_collision'] else \
                        'TIMEOUT' if info.get('done_timeout', False) else \
                        'Navigating'

            font   = cv2.FONT_HERSHEY_SIMPLEX
            color  = (255, 255, 255)
            shadow = (0, 0, 0)

            def put_text(img, text, pos, scale=0.55, thickness=1):
                cv2.putText(img, text, (pos[0] + 1, pos[1] + 1),
                            font, scale, shadow, thickness + 1)
                cv2.putText(img, text, pos, font, scale, color, thickness)

            put_text(frame_bgr, f'Speed:    {linear_v:+.2f} m/s',    (10, 25))
            put_text(frame_bgr, f'Steering: {angular_v:+.2f} rad/s', (10, 48))
            put_text(frame_bgr, f'Distance: {dist_m:.1f} m',         (10, 71))

            put_text(frame_bgr, f'Episode: {ep + 1}/{EPISODES}', (420, 25))
            put_text(frame_bgr, f'Step:    {step}',              (420, 48))
            put_text(frame_bgr, f'Status:  {status}',            (420, 71))
            put_text(frame_bgr, 'Policy: ONNX',                  (420, 94))

            fname = os.path.join(IMG_DIR, f'{frame_count:06d}.jpg')
            cv2.imwrite(fname, frame_bgr)
            frame_count += 1

        dist_m = float(obs[69]) * 50.0
        print(
            f'ep={ep + 1} '
            f'success={info["done_success"]} '
            f'collision={info["done_collision"]} '
            f'timeout={info.get("done_timeout", False)} '
            f'dist={dist_m:.1f}m '
            f'steps={step}'
        )

finally:
    env.close()
    cam.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()

print(f'\nSaved {frame_count} ONNX frames to {IMG_DIR}')
print('Convert to video:')
print(f'ffmpeg -r 10 -pattern_type glob -i "{IMG_DIR}/*.jpg" '
      f'-vcodec libx264 corridor_demo_onnx.mp4')