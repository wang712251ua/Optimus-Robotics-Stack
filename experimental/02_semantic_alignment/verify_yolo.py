import os
import time
import torch
from ultralytics import YOLO

def verify_environment():
    # 1. 显存与设备审计
    device = 0 if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print("❌ 错误：未检测到 GPU，这违反了 AWS G4dn (T4) 的工程纪律。")
        return
    
    print(f"✅ 检测到 GPU: {torch.cuda.get_device_name(0)}")
    
    # 2. 载入模型 (使用 Nano 版以匹配 T4 显存红线)
    # 第一次运行会自动下载 yolov8n.pt
    model = YOLO('yolov8n.pt') 

    # 3. 定义 COCO 验证集路径
    val_img_path = os.path.expanduser('~/Robotics/data/coco/images/val2017')
    if not os.path.exists(val_img_path):
        print(f"❌ 错误：找不到 COCO 路径 {val_img_path}，请检查目录。")
        return

    # 4. 推理性能测试 (取 50 张图片做采样)
    print("🚀 启动推理审计 (采样 50 张图片)...")
    images = [os.path.join(val_img_path, f) for f in os.listdir(val_img_path)[:50]]
    
    start_vram = torch.cuda.memory_reserved(0) / 1e9
    start_time = time.time()
    
    # 运行推理
    results = model.predict(source=images, imgsz=640, device=device, verbose=False)
    
    end_time = time.time()
    end_vram = torch.cuda.memory_reserved(0) / 1e9
    
    avg_latency = ((end_time - start_time) / 50) * 1000 # 毫秒

    # 5. 输出审计报告
    print("\n" + "="*30)
    print("📊 T4 推理审计报告")
    print("="*30)
    print(f"平均推理延迟 (Latency): {avg_latency:.2f} ms")
    print(f"推理显存占用 (VRAM): {end_vram - start_vram:.2f} GB")
    print(f"当前总显存占用: {end_vram:.2f} GB / 16.00 GB")
    print("="*30)

    if avg_latency < 20 and end_vram < 2.0:
        print("✅ 结论：环境合格。可以进入 Task 2 的 ROS 2 节点开发。")
    else:
        print("⚠️ 警告：延迟或显存超出预期，请检查是否开启了其他重型进程。")

if __name__ == "__main__":
    verify_environment()