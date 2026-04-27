# ==============================================================================
# OptimusState.msg
# AGI全家桶 · 机器人项目 · 核心状态接口
# Phase 5 整合版 · 结构冻结
#
# 设计原则（数据宪法）：
#   A类 Observation  — RL/IL唯一合法输入，感知层，禁止包含预测量或上帝视角
#   B类 Target       — 监督信号层，仅用于World Model训练和离线GRPO反思，禁止进RL
#   C类 Meta         — 通讯总线层，语义/协议/日志，禁止直接驱动控制输出
#
# PPO输入向量（79维固定，由state_builder.py负责打包）：
#   64  gnn_features
#    5  depth_sectors
#    3  goal_relative
#    3  robot_state
#    4  tactile_embedding[0:4]  ← 只取前4位，[4:16]为占位零不进PPO
#    9  vla_intent
#   ──
#   88  总维度
#
# 变更规则（宪法级）：
#   ✅ 只允许在B类/C类追加字段
#   ❌ 禁止删除任何字段
#   ❌ 禁止修改已有字段的语义
#   ❌ 禁止将B/C类字段移入A类
# ==============================================================================


# ── A类：Observation Fields ────────────────────────────────────────────────────
# 规则：只允许这些字段进入RL/IL的obs向量
# 规则：所有字段必须来自当前帧传感器，禁止包含预测量

# [同步]
float64 timestamp
# 消息时间戳，用于多传感器对齐，不进PPO obs

# [空间拓扑特征] 来源：GNN encoder_v2（10节点，已去除goal节点）
# topic: 由state_builder内部调用encoder生成
# 维度：64，进PPO
float32[64] gnn_features

# [局部避障深度] 来源：lidar_processor.py → /perception/depth_sectors
# 扇区顺序：[前, 右前, 左前, 右, 左]，归一化到[0,1]
# 维度：5，进PPO
float32[5] depth_sectors

# [目标引导] 来源：goal_manager.py，动态goal坐标转换
# 格式：[distance/10.0, sin(angle), cos(angle)]
# distance归一化除以10.0，angle相对机器人朝向
# 维度：3，进PPO
float32[3] goal_relative

# [运动状态] 来源：/model/vehicle_blue/odometry
# 格式：[linear_velocity, robot_heading, angular_velocity]
# 维度：3，进PPO
float32[3] robot_state

# [触觉感知] 来源：tactile_processor.py → /perception/tactile_embedding
# 格式：[front, rear, left, right, 0×12]
# 重要：PPO只读前4位，[4:16]为Phase6 Neuralink接口预留，全零占位
# 维度：16存储，4进PPO
float32[16] tactile_embedding

# [VLA空间语义] 来源：vla_grid_node_gz.py → /perception/vla_grid_occupancy
# 九宫格占用图：[TL,TC,TR,ML,MC,MR,BL,BC,BR]，0/1二值
# 更新频率：1-2Hz异步，state_builder缓存最新值，无新值时保持上一帧
# 维度：9，进PPO
# 过期处理：state_builder内部实现，超过3秒无新信号强制输出全零，不在msg层处理
int8[9] vla_intent


# ── B类：Target Fields ─────────────────────────────────────────────────────────
# 规则：禁止进入RL obs，仅用于World Model训练和离线GRPO反思
# 规则：实时运行时可为零，离线阶段由xAI模块回填

# [World Model监督信号] 来源：lidar_processor.py当前帧depth_sectors延迟一步
# 用途：one-step depth prediction的训练标签
# Phase5：独立训练，不进PPO闭环
float32[5] depth_prediction_target

# [GRPO离线奖励] 来源：实时运行时为0.0
# 用途：DeepSeek读取action_trace.json后离线回填，供GRPO偏好排序
# 宪法警示：禁止在实时控制中使用此字段
float32 intrinsic_reward


# ── C类：Meta Fields ───────────────────────────────────────────────────────────
# 规则：禁止直接驱动控制输出
# 规则：用于日志审计、接口预留、离线分析

# [仿真标志]
bool sim_source_flag
# True=Gazebo仿真，False=真实硬件，用于离线分析区分数据来源

# [原始YOLO输出] 来源：yolo_processor.py
# 用途：仅用于action_trace.json日志记录，不进PPO
# 动态数组：检测到N个目标则N×6维（x,y,w,h,conf,class_id）
# state_builder已通过GNN encoder将此信息转换为固定64维gnn_features
float32[] yolo_raw_detections

# [任务语义]
uint32 instruction_id
# [Phase5全零占位，禁止在Phase5读写，Phase6多任务训练时启用]

float32[128] instruction_embedding
# [Phase5全零占位，禁止在Phase5读写，xAI项目启动后填充，届时无需改msg结构]
# Embedding (128D)：是 输入指令（如“去左边找水泵”转化出的向量）

# [xAI寻宝任务接口] Phase5全为默认值，xAI项目填充
string xai_target_class
# 寻宝目标类别，如"fire_hydrant"，默认""

int8 xai_search_direction
# 搜索方向偏好：0=无, 1=LEFT, 2=RIGHT, 3=FRONT，默认0

string task_status
# 任务状态："searching"/"found"/"failed"，默认"searching"

# [GoalManager接口]
float32[2] current_goal
# 当前goal的世界坐标[x, y]，用于日志记录goal切换事件
# xAI项目通过GoalManager.update()修改，不直接写此字段

bool goal_updated
# 本帧goal是否被更新，用于action_trace.json记录goal切换事件

# [BCI接管接口] Phase5全为默认值，Neuralink项目填充
bool bci_active_flag
# True=BCI强制接管控制，False=PPO正常控制，默认False

float32[2] bci_override_signal
# BCI实时控制信号[linear_x, angular_z]，bci_active_flag=False时忽略

float32 bci_uncertainty
# BCI信号不确定度，供DeepSeek二阶审计，默认0.0

# [影子进化接口] DeepSeek离线反思专用
float32[128] meta_instruction_slot
# DeepSeek逻辑修正插槽，Phase5全零（Inactive）
# xAI项目异步回传时填充，不影响实时控制
# Slot (128D)：是 DeepSeek 的修正补丁 。例如 DeepSeek 发现模型总是往右偏，会通过这个 Slot 注入一个“偏左”的修正偏置。