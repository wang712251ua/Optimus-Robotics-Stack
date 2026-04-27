# ==============================================================================
# OptimusState.msg - AGI 全家桶：机器人项目核心状态接口
# 遵循 L2 Phase 1 "数据宪法" (State S Constitution)
# 冻结规则：仅允许在各分类末尾追加字段，严禁修改现有字段语义或分层逻辑
# ==============================================================================

# --- A 类：Observation Fields (感知观测层) ---
# [权限：RL/IL 策略网络可见，直接驱动控制决策]

float32[] bbox_relative_position  # 目标障碍物相对于机器人的 3D/2D 坐标 (由 YOLO/VLA 产生)
float32[] bbox_size               # 障碍物包围盒尺寸，用于几何空间避障判断
float32   robot_velocity          # 机器人当前线速度 (m/s)，用于控制平滑度审计
bool      collision_proximity_flag # 碰撞预警信号：由 SNN 或物理传感器触发，作为硬中断输入
float32[] tactile_embedding       # 触觉特征向量：由 Tactile Encoder 提取，严禁包含原始高频震动信号

# --- B 类：Supervision / Target Fields (监督目标层) ---
# [权限：RL 策略网络不可见！仅用于 World Model 监督与物理预测任务]
# [红线：严禁将此类字段作为 RL Observation 输入，防止上帝视角泄漏]

float32[] depth_prediction_target # 深度预测目标值：用于 Phase 5 One-step World Model 训练

# --- C 类：Metadata / Context Fields (元数据与上下文层) ---
# [权限：不直接参与底层控制循环，用于高层语义对齐与 VLA 推理]

uint32    instruction_id          # 当前执行任务的任务 ID，用于多任务管理与 Eval 审计
float32[] instruction_embedding   # 语言指令特征向量：由 VLA (PaliGemma-2) 生成，用于语义对齐，xAI 与机器人叙事对齐

# ==============================================================================
# 维护提醒：
# 1. 所有数组类型进入模型前须在 StateBuilder 中进行对齐与归一化。
# 2. 显存红线监控：本接口数据流通不得导致系统显存占用超过 13GB。
# ==============================================================================
