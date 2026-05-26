#!/usr/bin/env python3
"""
bci_bridge_node.py
==================
BCI 闭环演示节点

功能：
  1. 循环回放 EEG test set → Neural ODE 推理 → control mapping
  2. 以 10Hz 发布 /cmd_vel（vehicle_blue）
  3. 订阅 /bci_overhead 俯视相机图像
  4. OpenCV 叠加决策信息，保存帧图片
  5. 全部 trial 完成后合成 MP4 视频

每个 trial 持续 TRIAL_DURATION_SEC 秒（默认 2.5s），
在此期间持续发布当前 trial 的 cmd_vel，同时保存叠加帧。

运行前确认：
  - Gazebo 已启动 optimus_world_v4.sdf
  - ros_gz_bridge 已桥接 /bci_overhead 和 /model/vehicle_blue/cmd_vel
  - python3 -m pip install onnxruntime opencv-python numpy

运行方法：
  python3 bci_bridge_node.py

输出：
  /home/ubuntu/Robotics/my_scripts/bci_demo_frames/   帧图片
  /home/ubuntu/Robotics/my_scripts/bci_demo.mp4       合成视频
  /home/ubuntu/Robotics/my_scripts/bci_demo_report.json
"""

import os
import json
import time
import math
import threading

import numpy as np
import cv2
import onnxruntime as ort

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray

# ── 路径配置 ──────────────────────────────────────────────────────────────────

# EEG 数据（与 s4 脚本相同）
X_PATH      = "/home/ubuntu/BCI/data/processed/phase1/X.npy"
Y_PATH      = "/home/ubuntu/BCI/data/processed/phase1/y.npy"
SPLITS_PATH = "/home/ubuntu/BCI/data/processed/phase1/splits.json"
STATS_PATH  = "/home/ubuntu/BCI/models/phase3/neural_ode_v2_normalization_stats.npz"

# Neural ODE ONNX 模型（与 s4 脚本相同）
ENCODER_PATH    = "/home/ubuntu/BCI/models/phase3/encoder.onnx"
ODEFUNC_PATH    = "/home/ubuntu/BCI/models/phase3/odefunc.onnx"
CLASSIFIER_PATH = "/home/ubuntu/BCI/models/phase3/classifier.onnx"

# 输出目录
OUTPUT_DIR   = "/home/ubuntu/Robotics/my_scripts/bci_demo_frames"
VIDEO_PATH   = "/home/ubuntu/Robotics/my_scripts/bci_demo.mp4"
REPORT_PATH  = "/home/ubuntu/Robotics/my_scripts/bci_demo_report.json"

# ── 控制参数（与 s4 保持一致）────────────────────────────────────────────────
DEADZONE    = 0.6
DELTA_THETA = 0.15
DECAY       = 0.9
LINEAR_X    = 0.3
CLAMP       = 1.0

# ── 演示参数 ──────────────────────────────────────────────────────────────────
TRIAL_DURATION_SEC = 2.0   # 每个 trial 持续时间（秒）
MAX_TRIALS         = 45    # 最多跑36个trial（约1.5分钟）
PUBLISH_HZ         = 10.0  # cmd_vel 发布频率
FRAME_SAVE_HZ      = 10.0  # 图片保存频率（跟相机同步）
VIDEO_FPS          = 10    # 合成视频帧率

# ROS2 topic
CMD_VEL_TOPIC    = "/model/vehicle_blue/cmd_vel"
OVERHEAD_TOPIC   = "/bci_overhead"   # ros_gz_bridge 桥接后的 topic
BCI_SIGNAL_TOPIC = "/interface/bci_signal"

# ── 颜色配置（BGR）────────────────────────────────────────────────────────────
COLOR_LEFT   = (50,  200, 50)    # 绿
COLOR_RIGHT  = (50,  50,  220)   # 蓝
COLOR_NONE   = (180, 180, 180)   # 灰
COLOR_BG     = (20,  20,  20)    # 深色背景
COLOR_WHITE  = (240, 240, 240)
COLOR_YELLOW = (0,   220, 220)
COLOR_CONF   = (0,   180, 255)   # 橙


# ══════════════════════════════════════════════════════════════════════════════
# Neural ODE 推理（直接复用 s4 逻辑）
# ══════════════════════════════════════════════════════════════════════════════

class NeuralODEInference:
    def __init__(self):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        self.sess_enc = ort.InferenceSession(ENCODER_PATH, sess_options=opts, providers=providers)
        self.sess_ode = ort.InferenceSession(ODEFUNC_PATH, sess_options=opts, providers=providers)
        self.sess_cls = ort.InferenceSession(CLASSIFIER_PATH, sess_options=opts, providers=providers)
        print("✅ Neural ODE 模型已加载")

    def _run_odefunc(self, z):
        return self.sess_ode.run(["dzdt"], {"z": z})[0]

    def _rk4_step(self, z, dt):
        k1 = self._run_odefunc(z)
        k2 = self._run_odefunc(z + dt / 2 * k1)
        k3 = self._run_odefunc(z + dt / 2 * k2)
        k4 = self._run_odefunc(z + dt * k3)
        return z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    def infer(self, x: np.ndarray):
        """返回 (left_prob, right_prob, latency_ms)"""
        t0 = time.perf_counter()
        z  = self.sess_enc.run(["z0"], {"x": x})[0]
        for _ in range(4):
            z = self._rk4_step(z, dt=0.25)
        logits = self.sess_cls.run(["logits"], {"z1": z})[0][0]
        latency_ms = (time.perf_counter() - t0) * 1000
        exp   = np.exp(logits - np.max(logits))
        probs = exp / exp.sum()
        return float(probs[0]), float(probs[1]), latency_ms


def control_mapping(left_prob, right_prob, angular_z):
    if left_prob > DEADZONE and left_prob > right_prob:
        intent = "LEFT"
        angular_z -= DELTA_THETA
    elif right_prob > DEADZONE and right_prob > left_prob:
        intent = "RIGHT"
        angular_z += DELTA_THETA
    else:
        intent = "NONE"
        angular_z *= DECAY
    angular_z = float(np.clip(angular_z, -CLAMP, CLAMP))
    return intent, angular_z


# ══════════════════════════════════════════════════════════════════════════════
# 图像叠加
# ══════════════════════════════════════════════════════════════════════════════

def draw_overlay(frame: np.ndarray, info: dict) -> np.ndarray:
    """
    在俯视图右上角叠加半透明 HUD 面板，显示 BCI 决策信息。
    info keys: trial, total_trials, true_name, intent, confidence,
               angular_z, latency_ms, angular_z_history
    """
    h, w = frame.shape[:2]

    # ── HUD 面板（右上角，半透明黑底）────────────────────────────────────────
    panel_w, panel_h = 300, 220
    x0, y0 = w - panel_w - 10, 10
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h),
                  COLOR_BG, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # 意图颜色
    intent = info.get("intent", "NONE")
    if intent == "LEFT":
        icolor = COLOR_LEFT
    elif intent == "RIGHT":
        icolor = COLOR_RIGHT
    else:
        icolor = COLOR_NONE

    # ── 文字内容 ─────────────────────────────────────────────────────────────
    font      = cv2.FONT_HERSHEY_DUPLEX
    font_sm   = cv2.FONT_HERSHEY_SIMPLEX
    lh        = 32   # 行高

    # Trial 进度
    trial_str = f"Trial {info['trial']:03d} / {info['total_trials']:03d}"
    cv2.putText(frame, trial_str, (x0 + 10, y0 + 28),
                font_sm, 0.55, COLOR_WHITE, 1, cv2.LINE_AA)

    # 真实标签（小字）
    true_str = f"True: {info.get('true_name', '?')}"
    cv2.putText(frame, true_str, (x0 + 10, y0 + 52),
                font_sm, 0.48, (160, 160, 160), 1, cv2.LINE_AA)

    # 意图（大字 + 颜色）
    cv2.putText(frame, intent, (x0 + 10, y0 + 95),
                font, 1.1, icolor, 2, cv2.LINE_AA)

    # Confidence 进度条
    conf = info.get("confidence", 0.0)
    bar_x, bar_y = x0 + 10, y0 + 110
    bar_w_max = panel_w - 20
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w_max, bar_y + 14),
                  (60, 60, 60), -1)
    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + int(bar_w_max * conf), bar_y + 14),
                  icolor, -1)
    cv2.putText(frame, f"Conf: {conf:.3f}", (bar_x, bar_y + 30),
                font_sm, 0.48, COLOR_CONF, 1, cv2.LINE_AA)

    # angular_z
    az = info.get("angular_z", 0.0)
    az_str = f"angular_z: {az:+.3f}"
    cv2.putText(frame, az_str, (x0 + 10, y0 + 162),
                font_sm, 0.50, COLOR_YELLOW, 1, cv2.LINE_AA)

    # Latency
    lat = info.get("latency_ms", 0.0)
    cv2.putText(frame, f"Latency: {lat:.1f} ms", (x0 + 10, y0 + 188),
                font_sm, 0.48, COLOR_WHITE, 1, cv2.LINE_AA)

    # ── angular_z 历史曲线（左下角）──────────────────────────────────────────
    history = info.get("angular_z_history", [])
    if len(history) > 1:
        ch, cw = 80, 200
        cx0, cy0 = 10, h - ch - 10
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (cx0, cy0), (cx0 + cw, cy0 + ch),
                      COLOR_BG, -1)
        cv2.addWeighted(overlay2, 0.7, frame, 0.3, 0, frame)
        cv2.putText(frame, "angular_z", (cx0 + 4, cy0 + 14),
                    font_sm, 0.38, (150, 150, 150), 1, cv2.LINE_AA)
        # 归一化并绘点
        disp = history[-cw:] if len(history) > cw else history
        n = len(disp)
        mid_y = cy0 + ch // 2
        scale = (ch // 2 - 6) / max(CLAMP, 1e-6)
        for i in range(1, n):
            x1 = cx0 + int((i - 1) / max(n - 1, 1) * cw)
            x2 = cx0 + int(i / max(n - 1, 1) * cw)
            y1 = mid_y - int(disp[i - 1] * scale)
            y2 = mid_y - int(disp[i] * scale)
            cv2.line(frame, (x1, y1), (x2, y2), COLOR_YELLOW, 1)
        cv2.line(frame, (cx0, mid_y), (cx0 + cw, mid_y),
                 (80, 80, 80), 1)

    # ── BCI 标识（左上角）────────────────────────────────────────────────────
    cv2.putText(frame, "BCI DEMO", (10, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 180), 2, cv2.LINE_AA)
    cv2.putText(frame, "Neural ODE | EEG Replay", (10, 52),
                font_sm, 0.38, (120, 200, 160), 1, cv2.LINE_AA)

    return frame


# ══════════════════════════════════════════════════════════════════════════════
# ROS2 节点
# ══════════════════════════════════════════════════════════════════════════════

class BCIBridgeNode(Node):

    def __init__(self, model: NeuralODEInference, X_norm, y, test_idx):
        super().__init__("bci_bridge_node")

        self._model    = model
        self._X_norm   = X_norm
        self._y        = y
        self._test_idx = test_idx

        # 当前 trial 状态（线程共享，由推理线程写，图像回调读）
        self._lock     = threading.Lock()
        self._cur_info = {
            "trial": 0, "total_trials": len(test_idx),
            "true_name": "?", "intent": "NONE",
            "confidence": 0.0, "angular_z": 0.0,
            "latency_ms": 0.0, "angular_z_history": [],
        }
        self._cur_twist = Twist()   # 当前要发布的速度
        self._frame_count = 0
        self._done        = False

        # ── 发布者 ────────────────────────────────────────────────────────────
        self._cmd_pub = self.create_publisher(Twist, CMD_VEL_TOPIC, 10)

        # BCI state 发布（让 state_builder 记录 bci_active=True）
        self._bci_pub = self.create_publisher(
            Float32MultiArray, BCI_SIGNAL_TOPIC, 10)

        # ── 订阅俯视相机 ──────────────────────────────────────────────────────
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=2)
        self.create_subscription(
            Image, OVERHEAD_TOPIC, self._image_cb, qos)

        # ── 10Hz cmd_vel 定时发布 ─────────────────────────────────────────────
        self.create_timer(1.0 / PUBLISH_HZ, self._publish_cmd)

        # ── 推理主循环在独立线程跑，不阻塞 spin ──────────────────────────────
        self._infer_thread = threading.Thread(
            target=self._inference_loop, daemon=True)
        self._infer_thread.start()

        self.get_logger().info(
            f"✅ BCIBridgeNode 已启动 | "
            f"trials={len(test_idx)} | "
            f"每 trial {TRIAL_DURATION_SEC}s"
        )

    # ── cmd_vel 定时发布 ──────────────────────────────────────────────────────

    def _publish_cmd(self):
        if self._done:
            # 演示结束，停车
            stop = Twist()
            self._cmd_pub.publish(stop)
            return
        with self._lock:
            self._cmd_pub.publish(self._cur_twist)
            # 同步发布 bci_signal 让 state_builder 记录
            bci_msg = Float32MultiArray()
            bci_msg.data = [
                1.0,
                self._cur_twist.linear.x,
                self._cur_twist.angular.z,
            ]
            self._bci_pub.publish(bci_msg)

    # ── 图像回调：叠加 HUD 并保存 ─────────────────────────────────────────────

    def _image_cb(self, msg: Image):
        if self._done:
            return
        try:
            # 手动解码 RGB8
            dtype = np.uint8
            img = np.frombuffer(msg.data, dtype=dtype)
            if msg.encoding == "rgb8":
                img = img.reshape((msg.height, msg.width, 3))
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            elif msg.encoding == "bgr8":
                img = img.reshape((msg.height, msg.width, 3))
            else:
                # 尝试通用转换
                img = img.reshape((msg.height, msg.width, -1))
                img = img[:, :, :3].copy()

            with self._lock:
                info = dict(self._cur_info)
                info["angular_z_history"] = list(self._cur_info["angular_z_history"])

            frame = draw_overlay(img, info)

            fname = os.path.join(OUTPUT_DIR, f"frame_{self._frame_count:06d}.png")
            cv2.imwrite(fname, frame)
            self._frame_count += 1

        except Exception as e:
            self.get_logger().warn(f"图像处理失败: {e}")

    # ── 推理主循环（独立线程）────────────────────────────────────────────────

    def _inference_loop(self):
        results       = []
        angular_z     = 0.0
        az_history    = []
        correct        = 0
        raw_correct    = 0

        # 热身
        dummy = self._X_norm[self._test_idx[0]:self._test_idx[0]+1].astype(np.float32)
        for _ in range(5):
            self._model.infer(dummy)
        print("✅ Neural ODE 热身完成，开始回放...\n")

        for i, idx in enumerate(self._test_idx[:MAX_TRIALS]):
            trial_num  = i + 1
            x          = self._X_norm[idx:idx+1].astype(np.float32)
            true_label = int(self._y[idx])
            true_name  = "LEFT" if true_label == 0 else "RIGHT"

            left_prob, right_prob, latency_ms = self._model.infer(x)
            intent, angular_z = control_mapping(left_prob, right_prob, angular_z)

            conf          = max(left_prob, right_prob)
            pred_name_raw = "LEFT" if left_prob > right_prob else "RIGHT"
            if pred_name_raw == true_name:
                raw_correct += 1
            if intent == true_name:
                correct += 1

            az_history.append(angular_z)

            # 更新共享状态
            twist = Twist()
            twist.linear.x  = LINEAR_X
            twist.angular.z = angular_z

            with self._lock:
                self._cur_twist = twist
                self._cur_info.update({
                    "trial":            trial_num,
                    "total_trials":     min(len(self._test_idx), MAX_TRIALS),
                    "true_name":        true_name,
                    "intent":           intent,
                    "confidence":       round(conf, 4),
                    "angular_z":        round(angular_z, 4),
                    "latency_ms":       round(latency_ms, 2),
                    "angular_z_history": list(az_history[-MAX_TRIALS:]),
                })

            print(
                f"[Trial {trial_num:03d}/{len(self._test_idx)}] "
                f"True:{true_name:<5} | Pred:{intent:<5} | "
                f"Conf:{conf:.3f} | az:{angular_z:+.3f} | {latency_ms:.1f}ms"
            )

            results.append({
                "trial":       trial_num,
                "sample_idx":  int(idx),
                "true_name":   true_name,
                "pred_raw":    pred_name_raw,
                "intent":      intent,
                "confidence":  round(conf, 4),
                "angular_z":   round(angular_z, 4),
                "latency_ms":  round(latency_ms, 3),
                "bci_cmd_vel": [LINEAR_X, round(angular_z, 4)],
            })

            # 持续该意图 TRIAL_DURATION_SEC 秒
            time.sleep(TRIAL_DURATION_SEC)

        # ── 演示结束 ──────────────────────────────────────────────────────────
        self._done = True
        n = min(len(self._test_idx), MAX_TRIALS)
        none_count = sum(1 for r in results if r["intent"] == "NONE")

        print(f"\n── 统计 ───────────────────────────────")
        print(f"  总 trial 数    : {n}")
        print(f"  原始模型准确率 : {raw_correct/n:.4f}")
        print(f"  控制意图准确率 : {correct/n:.4f}")
        print(f"  NONE 触发次数  : {none_count} ({none_count/n*100:.1f}%)")
        print(f"  保存帧数       : {self._frame_count}")

        # 保存报告
        report = {
            "total_trials":         n,
            "raw_model_accuracy":   round(raw_correct / n, 4),
            "control_accuracy":     round(correct / n, 4),
            "none_count":           none_count,
            "none_ratio":           round(none_count / n, 4),
            "frames_saved":         self._frame_count,
            "trial_duration_sec":   TRIAL_DURATION_SEC,
            "trials":               results,
        }
        with open(REPORT_PATH, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\n💾 报告已保存: {REPORT_PATH}")

        # 合成视频
        self._build_video()

    # ── 图片合成视频 ──────────────────────────────────────────────────────────

    def _build_video(self):
        frames = sorted([
            f for f in os.listdir(OUTPUT_DIR) if f.endswith(".png")
        ])
        if not frames:
            print("⚠️  没有帧图片，跳过视频合成")
            return

        sample = cv2.imread(os.path.join(OUTPUT_DIR, frames[0]))
        h, w   = sample.shape[:2]

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(VIDEO_PATH, fourcc, VIDEO_FPS, (w, h))

        for fname in frames:
            img = cv2.imread(os.path.join(OUTPUT_DIR, fname))
            if img is not None:
                writer.write(img)

        writer.release()
        print(f"🎬 视频已合成: {VIDEO_PATH}  ({len(frames)} 帧, {VIDEO_FPS}fps)")
        print(f"   时长约 {len(frames)/VIDEO_FPS:.1f} 秒")


# ══════════════════════════════════════════════════════════════════════════════
# 主程序
# ══════════════════════════════════════════════════════════════════════════════

def main():
    # ── 加载数据 ──────────────────────────────────────────────────────────────
    print("📂 加载 EEG 数据...")
    X = np.load(X_PATH)
    y = np.load(Y_PATH)
    with open(SPLITS_PATH) as f:
        splits = json.load(f)
    test_idx = splits["subject_split"]["test_idx"]

    stats  = np.load(STATS_PATH)
    X_norm = (X - stats["mean"]) / stats["std"]
    print(f"   test set: {len(test_idx)} trials")

    # ── 加载模型 ──────────────────────────────────────────────────────────────
    model = NeuralODEInference()

    # ── 创建输出目录 ──────────────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"📁 帧图片目录: {OUTPUT_DIR}")

    # ── ROS2 ─────────────────────────────────────────────────────────────────
    rclpy.init()
    node = BCIBridgeNode(model, X_norm, y, test_idx)

    print("\n⏳ 等待 Gazebo 相机就绪（3秒）...")
    time.sleep(3.0)

    print("🚀 开始演示\n")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\n⚠️  用户中断")
    finally:
        # 确保停车
        stop = Twist()
        node._cmd_pub.publish(stop)

        # 如果推理还在跑，等它结束
        if node._infer_thread.is_alive():
            print("等待推理线程结束...")
            node._infer_thread.join(timeout=5.0)

        node.destroy_node()
        rclpy.shutdown()
        print("✅ 节点已关闭")


if __name__ == "__main__":
    main()
