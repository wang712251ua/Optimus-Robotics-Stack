import numpy as np

class TactileProcessor:
    """
    遵循 L2 Phase 1 宪法：Tactile Encoder = Signal Processing Module
    负责：对齐、归一化、零漂校准。
    """
    def __init__(self):
        self.last_observation = None
        # 归一化基准：基于数据集观测值
        self.baro_mean = 165.0 
        self.imu_std = 9.8

    def process(self, imu_data, baro_data):
        """
        imu_data: list or ndarray [x, y, z]
        baro_data: float (压力值)
        """
        # 1. 归一化处理 
        # 防止 Baro (如 165) 淹没 IMU (如 -1.45)
        norm_baro = (baro_data - self.baro_mean) / 10.0
        norm_imu = np.array(imu_data) / self.imu_std
        
        current_feat = np.concatenate([[norm_baro], norm_imu])
        
        # 2. 零漂校准与 Delta 提取 
        if self.last_observation is None:
            self.last_observation = current_feat
            delta_feat = np.zeros(16)
        else:
            delta_feat = np.zeros(16)
            # 计算变化值
            diff = current_feat - self.last_observation
            delta_feat[:len(diff)] = diff
            self.last_observation = current_feat

        # 3. 输出固定 16 维特征向量 
        return delta_feat.tolist()