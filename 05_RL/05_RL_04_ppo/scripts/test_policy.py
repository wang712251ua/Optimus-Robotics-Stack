# test_policy.py 完整替换
import os
import cv2
import numpy as np
import time
import random
from stable_baselines3 import PPO
from gazebo_env import GazeboEnv

import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--model',    type=str, required=True)
parser.add_argument('--level',    type=int, default=99)
parser.add_argument('--episodes', type=int, default=5)
parser.add_argument('--goal',     type=str, default='near',
                    choices=['near', 'mid', 'far'])
args = parser.parse_args()

MODEL_PATH = args.model
LEVEL      = args.level
EPISODES   = args.episodes

# 图片保存目录
IMG_DIR = os.path.expanduser('~/Robotics/demo_frames')
os.makedirs(IMG_DIR, exist_ok=True)

import rclpy
from sensor_msgs.msg import Image as RosImage
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

class CameraNode(Node):
    def __init__(self):
        super().__init__('camera_node')
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=1)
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

if not rclpy.ok():
    rclpy.init()
cam = CameraNode()

group_order = ''.join(random.choices(['A','B','C'], k=3))
env = GazeboEnv(level=LEVEL, collision_phase=2,
                corridor_group_order=group_order,
                corridor_goal_pos=args.goal)
model = PPO.load(MODEL_PATH, env=env)

frame_count = 0

for ep in range(EPISODES):
    env._corridor_group_order = ''.join(random.choices(['A','B','C'], k=3))
    obs, _ = env.reset()
    done = False
    step = 0

    while not done:
        action, _ = model.predict(obs, deterministic=True)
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
                    'COLLISION' if info['done_collision'] else 'Navigating'

        font   = cv2.FONT_HERSHEY_SIMPLEX
        color  = (255, 255, 255)
        shadow = (0, 0, 0)

        def put_text(img, text, pos, scale=0.55, thickness=1):
            cv2.putText(img, text, (pos[0]+1, pos[1]+1),
                        font, scale, shadow, thickness+1)
            cv2.putText(img, text, pos, font, scale, color, thickness)

        # 左上角
        put_text(frame_bgr, f'Speed:    {linear_v:+.2f} m/s',   (10, 25))
        put_text(frame_bgr, f'Steering: {angular_v:+.2f} rad/s',(10, 48))
        put_text(frame_bgr, f'Distance: {dist_m:.1f} m',        (10, 71))

        # 右上角
        put_text(frame_bgr, f'Episode: {ep+1}/{EPISODES}', (420, 25))
        put_text(frame_bgr, f'Step:    {step}',            (420, 48))
        put_text(frame_bgr, f'Status:  {status}',          (420, 71))

        # 保存
        fname = os.path.join(IMG_DIR, f'{frame_count:06d}.jpg')
        cv2.imwrite(fname, frame_bgr)
        frame_count += 1

    print(f'ep={ep+1} success={info["done_success"]} '
          f'dist={dist_m:.1f}m steps={step}')

env.close()
print(f'\nSaved {frame_count} frames to {IMG_DIR}')
print('Convert to video:')
print(f'ffmpeg -r 10 -pattern_type glob -i "{IMG_DIR}/ep*.jpg" '
      f'-vcodec libx264 corridor_demo.mp4')