import pandas as pd
import os

# 1. 探测第一层目录结构
base_path = './pickles_30'
if os.path.exists(base_path):
    textures = sorted(os.listdir(base_path))
    print(f"检测到纹理目录 (Texture): {textures[:3]} ... 等共 {len(textures)} 个")
    
    # 2. 深入探测一个具体的 pickle 文件
    # 假设路径结构为: pickles_30/texture_01/full_imu/ (根据你的 ls 结果推测)
    # 我们先自动找一个文件路径
    TARGET_SENSOR = "full_baro"   # ← 改成 "full_imu" 即可
    found_file = None
    for root, dirs, files in os.walk(base_path):
        if TARGET_SENSOR not in root:
            continue
        for file in files:
            if file.endswith('.pkl'):
                found_file = os.path.join(root, file)
                break
        if found_file: break

    if found_file:
        print(f"\n正在尝试读取文件: {found_file}")
        try:
            df = pd.read_pickle(found_file)
            print("\n✅ 数据读取成功！")
            print("-" * 30)
            print("数据列名 (Fields):", df.columns.tolist())
            print("\n前 5 行样本:")
            print(df.head())
        except Exception as e:
            print(f"\n❌ 读取失败: {e}")
    else:
        print("\n❌ 未能在子目录中找到 .pickle 文件，请确认解压是否完整。")
else:
    print(f"❌ 找不到目录: {base_path}")