# ==============================================================================
# OptimusState.msg - AGI 全家桶：机器人项目核心状态接口 (L2+ Phase 1 v1.2 最终版)
# 遵循 L2 Phase 1 "数据宪法" (State S Constitution) 与 "影子进化协议"
# 冻结规则：仅允许在各分类末尾追加字段，严禁修改现有字段语义或分层逻辑
# ==============================================================================

# --- A 类：Observation Fields (感知观测层) ---
# [权限：RL/IL 策略网络可见]

float32[] bbox_relative_position   # 目标障碍物相对于机器人的 3D/2D 坐标
float32[] bbox_size                # 障碍物包围盒尺寸
float32   robot_velocity           # 机器人当前线速度 (m/s)
bool      collision_proximity_flag  # 碰撞预警信号 (由 SNN 或物理传感器触发)
float32[16] tactile_embedding      # 触觉特征向量 (固定 16 维)
float32   depth_or_distance        # 当前正面核心深度值
float32   robot_heading            # 机器人朝向角
# [新增] 多体感知数据 (YOLOv8 实时流)
# 格式: [count, cls1, x1, y1, w1, h1, conf1, ...] (Stride=6)
float32[] yolo_multi_data
float64 timestamp    # ROS时间戳 sec + nanosec*1e-9，人类可读格式
# [新增 Gazebo感知专用] 3D障碍物数据（由gz_yolo_perception_node_v2产生）
# 格式: [count, dx,dy,dz,conf,radius, ...] stride=5
# Gazebo模式：此字段有效，yolo_multi_data为空
# CARLA模式：yolo_multi_data有效，此字段为空
# graph_constructor根据sim_source_flag选择数据源
float32[] obstacle_3d_data

# --- B 类：Supervision / Target Fields (监督目标层) ---
# [权限：RL 策略不可见！仅用于 World Model 监督与 DeepSeek 影子反思]

float32[] depth_prediction_target  # 深度预测目标值
float32[] future_state_proxy       # 未来状态占位符
float32   intrinsic_reward         # [新增] 影子进化必备：内在奖励信号，用于 GRPO 离线对齐

# --- C 类：Metadata / Context Fields (元数据与上下文层) ---
# [权限：不直接参与底层控制循环，用于高层语义对齐与 DeepSeek 审计]

uint32    instruction_id           # 任务 ID
float32[] instruction_embedding    # 语言指令特征向量 (由 PaliGemma-2 生成)
bool      sim_source_flag          # 数据源标识 (True: Sim, False: Real)
int8      vla_intent_t             # [新增] 影子进化必备：当前 VLA 输出的离散语义/意图标签
float32[128] meta_instruction_slot # [新增] DeepSeek 升级必备：128 维逻辑修正插槽 (Inactive) 
# [新增] 空间语义占用 (Claude VLA 异步流)
# 格式: 9位序列 (0/1)，代表九宫格占据状态
int8[9] vla_grid_occupancy

# ==============================================================================
# 维护提醒：
# 1. 影子进化：本结构的所有字段必须能够实时序列化至 action_trace.json 。
# 2. 逻辑插槽：meta_instruction_slot 目前仅作为占位，严禁在 Phase 1-4 中赋予控制权重。
# 3. 隔离红线：intrinsic_reward 仅用于离线学习，绝对禁止反馈至实时控制闭环。
# ==============================================================================
