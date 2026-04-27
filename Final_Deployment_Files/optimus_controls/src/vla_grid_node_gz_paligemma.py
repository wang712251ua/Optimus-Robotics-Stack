import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int8MultiArray
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import numpy as np
import cv2
import base64
# import os
import threading
from concurrent.futures import ThreadPoolExecutor
import anthropic

import torch
from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor, BitsAndBytesConfig
from PIL import Image as PILImage


# ==============================================================================
# vla_grid_node_gz.py
# Gazebo版VLA九宫格节点，与vla_grid_node.py（CARLA版）并列运行，按需选择
#
# 与CARLA版的唯一区别：
#   图像来源从CARLA API换为订阅 /rgbd_camera/image ROS2话题
#   其余逻辑（Prompt、解析、API调用、发布）完全相同
# ==============================================================================

# 与CARLA版完全相同的Prompt
GRID_PROMPT = """<image>You are a spatial occupancy module for a robot.
The image comes from the front camera. 
Divide the image into a 3x3 grid:
TOP-LEFT, TOP-CENTER, TOP-RIGHT
MIDDLE-LEFT, MIDDLE-CENTER, MIDDLE-RIGHT
BOTTOM-LEFT, BOTTOM-CENTER, BOTTOM-RIGHT

Task: Identify regions occupied by physical obstacles (cars, fire hydrants, trucks). 
CRITICAL RULES:
1. Ignore the flat ground surface and horizon line.
2. DO NOT explain your reasoning.
3. Output the occupied regions inside <occupied></occupied> tags, separated by commas.
4. If no regions are occupied, output <occupied>NONE</occupied>.

EXAMPLE OUTPUT: <occupied>MIDDLE-CENTER, BOTTOM-CENTER</occupied>"""

# 与CARLA版完全相同的区域定义
REGIONS = [
    "TOP-LEFT",    "TOP-CENTER",    "TOP-RIGHT",
    "MIDDLE-LEFT", "MIDDLE-CENTER", "MIDDLE-RIGHT",
    "BOTTOM-LEFT", "BOTTOM-CENTER", "BOTTOM-RIGHT"
]

import re

def parse_to_grid(model_output):
    """先尝试解析<occupied>标签，失败则直接在全文搜索区域名"""
    match = re.search(
        r'<occupied>(.*?)</occupied>',
        model_output,
        re.IGNORECASE | re.DOTALL
    )
    if match:
        clean_content = match.group(1).upper().strip()
        if "NONE" in clean_content:
            return [0] * 9
        return [1 if r in clean_content else 0 for r in REGIONS]

    # 无标签fallback：直接在全文搜索区域关键词
    upper = model_output.upper()
    if "NONE" in upper and not any(r in upper for r in REGIONS):
        return [0] * 9
    return [1 if r in upper else 0 for r in REGIONS]

class VlaGridNodeGz(Node):
    def __init__(self):
        super().__init__('vla_grid_node_gz')
        self.bridge = CvBridge()

        # 本地 PaliGemma（4-bit 量化）
        model_id = os.environ.get("PALIGEMMA_MODEL_ID", "google/paligemma-3b-mix-224")
        self.get_logger().info(f'⏳ 加载本地模型: {model_id}，首次约1-2分钟...')
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4"
        )
        self.pg_processor = PaliGemmaProcessor.from_pretrained(model_id)
        self.pg_model = PaliGemmaForConditionalGeneration.from_pretrained(
            model_id, quantization_config=bnb_config, device_map="auto"
        )
        self.pg_model.eval()
        torch.cuda.empty_cache()
        self.get_logger().info(
            f'✅ 本地模型加载完成 | '
            f'VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB'
        )

        # Claude 调用暂时注释，双验证时取消以下两行：
        # api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        # self.claude = anthropic.Anthropic(api_key=api_key)
        # self.claude_model = "claude-haiku-4-5-20251001"

        # 发布者（与CARLA版相同话题）
        self.publisher_ = self.create_publisher(
            Int8MultiArray, '/perception/vla_grid_occupancy', 10)

        # 异步线程池（与CARLA版相同）
        self.thread_pool = ThreadPoolExecutor(max_workers=1)
        self.last_img = None
        self.processing_lock = threading.Lock()
        self.is_processing = False

        # 订阅Gazebo RGB图像（替代CARLA相机回调）
        self.image_sub = self.create_subscription(
            Image, '/rgbd_camera/image', self._image_callback, 10)

        # 1Hz定时器（与CARLA版相同）
        self.create_timer(1.0, self.timer_callback)

        self.get_logger().info(
            '✅ VLA九宫格节点(Gazebo版)已启动 | '
            '模型: claude-haiku-4-5 | 频率: 1Hz')

    def _image_callback(self, msg):
        """订阅ROS2图像话题，缓存最新帧（替代CARLA的camera.listen）"""
        frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        with self.processing_lock:
            self.last_img = frame.copy()

    def timer_callback(self):
        """1Hz触发：若上一轮未完成则跳过（与CARLA版相同）"""
        if self.is_processing or self.last_img is None:
            return
        self.is_processing = True
        with self.processing_lock:
            img_copy = self.last_img.copy()
        self.thread_pool.submit(self._run_inference, img_copy)

    @torch.inference_mode()   # 不建计算图，省显存+加速
    def _run_inference(self, img):
        try:
            pg_prompt = GRID_PROMPT
            # (
            #     "<image>Divide image into 3x3 grid: "
            #     "TOP-LEFT TOP-CENTER TOP-RIGHT "
            #     "MIDDLE-LEFT MIDDLE-CENTER MIDDLE-RIGHT "
            #     "BOTTOM-LEFT BOTTOM-CENTER BOTTOM-RIGHT. "
            #     "List cells with physical obstacles (cars, trucks, fire hydrants). "
            #     "Ignore ground and sky. "
            #     "Output only: <occupied>CELL</occupied> or <occupied>NONE</occupied>."
            # )
            pil_img = PILImage.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            inputs = self.pg_processor(
                text=pg_prompt, images=pil_img, return_tensors="pt"
            ).to("cuda")
            input_len = inputs["input_ids"].shape[-1]

            out = self.pg_model.generate(
                **inputs,
                max_new_tokens=30,  # 输出格式简单，30足够
                do_sample=False     # 贪心解码，稳定且省内存
            )
            raw_text = self.pg_processor.decode(
                out[0][input_len:], skip_special_tokens=True
            ).strip()

            grid_data = parse_to_grid(raw_text)
            has_tag = '<occupied>' in raw_text.lower()

            msg = Int8MultiArray()
            msg.data = grid_data
            self.publisher_.publish(msg)
            self.get_logger().info(
                f'Grid: {grid_data} | '
                f'tag:{"✅" if has_tag else "⚠️无标签"} | '
                f'VRAM: {torch.cuda.memory_allocated()/1e9:.2f}GB | '
                f'{raw_text[:60]}'
            )

            # Claude 对比调用暂时注释，双验证时取消以下块：
            # _, buffer = cv2.imencode('.jpg', img)
            # img_b64 = base64.b64encode(buffer).decode('utf-8')
            # response = self.claude.messages.create(
            #     model=self.claude_model, max_tokens=50,
            #     messages=[{"role": "user", "content": [
            #         {"type": "image", "source": {
            #             "type": "base64", "media_type": "image/jpeg", "data": img_b64
            #         }},
            #         {"type": "text", "text": GRID_PROMPT}
            #     ]}]
            # )
            # claude_raw = response.content[0].text.strip()
            # claude_grid = parse_to_grid(claude_raw)
            # match = "✅一致" if claude_grid == grid_data else "❌差异"
            # self.get_logger().info(f'[对比] Claude:{claude_grid} PaliGemma:{grid_data} {match}')

        except Exception as e:
            self.get_logger().error(f'推理失败: {e}')
        finally:
            self.is_processing = False

    def destroy_node(self):
        """清理资源（Gazebo版不需要销毁CARLA传感器）"""
        self.thread_pool.shutdown(wait=False)
        super().destroy_node()


def main():
    rclpy.init()
    try:
        node = VlaGridNodeGz()
        rclpy.spin(node)
    except RuntimeError as e:
        print(f"节点初始化失败: {e}")
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()


if __name__ == '__main__':
    main()
