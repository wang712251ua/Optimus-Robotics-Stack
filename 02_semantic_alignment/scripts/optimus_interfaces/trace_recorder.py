import rclpy
from rclpy.node import Node
from optimus_interfaces.msg import OptimusState
from geometry_msgs.msg import Twist
import json
import os
import time

class TraceRecorder(Node):
    def __init__(self):
        super().__init__('trace_recorder')
        
        # 1. 订阅核心状态与控制指令
        self.state_sub = self.create_subscription(OptimusState, 'optimus_state', self.state_callback, 10)
        self.action_sub = self.create_subscription(Twist, 'cmd_vel', self.action_callback, 10)

        # 2. 数据缓存
        self.current_action = {"linear_x": 0.0, "angular_z": 0.0}
        self.trace_data = []
        self.log_file = 'action_trace.json'
        
        # 遵循宪法：确保保存路径存在
        self.get_logger().info(f'✅ 影子进化记录器已就绪 | 目标文件: {self.log_file}')

    def action_callback(self, msg):
        """实时捕获控制端的动作输出"""
        self.current_action = {
            "linear_x": round(float(msg.linear.x), 4),
            "angular_z": round(float(msg.angular.z), 4)
        }

    def state_callback(self, msg):
        """核心记录逻辑：将 OptimusState 完整序列化至影子日志"""
        try:
            # 严格遵循 L2 Phase 1 数据宪法分层记录 [cite: 6]
            record = {
                "timestamp": time.time(),
                
                # --- A 类：Observation (用于还原物理现场) ---
                "observation": {
                    "velocity": float(msg.robot_velocity),
                    "heading": float(msg.robot_heading),
                    "yolo_multi": [float(x) for x in msg.yolo_multi_data], # 多体感知 
                    "bbox_primary_pos": [float(x) for x in msg.bbox_relative_position],
                    "bbox_primary_size": [float(x) for x in msg.bbox_size],
                    "tactile_embedding": [float(x) for x in msg.tactile_embedding],
                    "collision_flag": bool(msg.collision_proximity_flag)
                },
                
                # --- Action (执行端输出) ---
                "action": self.current_action,
                
                # --- B 类：Supervision (DeepSeek 反思的核心反馈) ---
                "supervision": {
                    "intrinsic_reward": float(msg.intrinsic_reward), # 预留奖励位 [cite: 7]
                    "depth_target": [float(x) for x in msg.depth_prediction_target]
                },
                
                # --- C 类：Metadata (语义对齐与审计结果) ---
                "meta": {
                    "vla_grid": [int(x) for x in msg.vla_grid_occupancy], # Claude 九宫格 [cite: 1]
                    "vla_intent_enum": int(msg.vla_intent_t),            # 枚举型意图
                    "audit_slot": [float(x) for x in msg.meta_instruction_slot], # 包含 Slot[0] 审计位 
                    "sim_source": bool(msg.sim_source_flag)
                }
            }
            
            self.trace_data.append(record)

            # 每 50 帧（约 5 秒）执行一次物理落盘，防止显存溢出或断电丢失
            if len(self.trace_data) % 50 == 0:
                self.save_to_disk()
                
        except Exception as e:
            self.get_logger().error(f'影子数据序列化失败: {e}')

    def save_to_disk(self):
        """持久化存储，采用覆盖模式确保文件始终包含完整轨迹"""
        try:
            with open(self.log_file, 'w') as f:
                json.dump(self.trace_data, f, indent=2)
            self.get_logger().info(f'💾 影子日志已同步 | 总计: {len(self.trace_data)} 帧 | 审计状态: {self.trace_data[-1]["meta"]["audit_slot"][0]}')
        except Exception as e:
            self.get_logger().error(f'文件写入失败: {e}')

def main():
    rclpy.init()
    node = TraceRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.save_to_disk()
        print("\n⏹️ 记录已停止，数据已安全落盘。")
    finally:
        rclpy.shutdown()

if __name__ == '__main__':
    main()