import numpy as np
from tactile_processor import TactileProcessor

def verify_tactile():
    proc = TactileProcessor()
    
    # 模拟输入：IMU 受到向上 1g 加速度，气压计受到轻微挤压 (175)
    test_imu = [0.0, 0.0, 9.8] 
    test_baro = 175.0
    
    # 执行处理
    # 第一次 process 会返回全 0（因为没有 last_observation 进行 delta 计算）
    _ = proc.process(test_imu, test_baro)
    
    # 第二次模拟变化：挤压加剧 (185)
    result = proc.process(test_imu, 185.0)
    
    print("-" * 30)
    print(f"验证结果 (Tactile Embedding):")
    print(f"维度: {len(result)} (预期: 16)")
    print(f"前 4 位数值: {result[:4]}")
    
    # 验证断言
    assert len(result) == 16, "维度不符合 16 维宪法！"
    assert result[0] > 0, "气压增加，Delta 应该是正数！"
    print("✅ 验证通过：符合 Phase 1 信号处理宪法。")

if __name__ == "__main__":
    verify_tactile()