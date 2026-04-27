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
        self.state_sub = self.create_subscription(OptimusState, 'optimus_state', self.state_callback, 10)
        self.action_sub = self.create_subscription(Twist, 'cmd_vel', self.action_callback, 10)

        self.current_action = {"linear_x": 0.0, "angular_z": 0.0}
        self.trace_data = []
        self.log_file = 'action_trace.json'
        self.get_logger().info(f'影子日志记录器启动 (数据类型已修正)')

    def action_callback(self, msg):
        self.current_action = {"linear_x": float(msg.linear.x), "angular_z": float(msg.angular.z)}

    def state_callback(self, msg):
        # 强制显式类型转换：防止 float32 导致 JSON 序列化失败
        try:
            record = {
                "timestamp": time.time(),
                "observation": {
                    "velocity": float(msg.robot_velocity),
                    "heading": float(msg.robot_heading),
                    # 使用列表推导式确保每个 numpy.float32 都变为原生 float
                    "tactile_feat": [float(x) for x in msg.tactile_embedding],
                    "collision_flag": bool(msg.collision_proximity_flag)
                },
                "action": self.current_action,
                "supervision": {
                    "intrinsic_reward": float(msg.intrinsic_reward),
                    "depth_target": [float(x) for x in msg.depth_prediction_target]
                },
                "meta": {
                    "vla_intent": str(msg.vla_intent_t),
                    "sim_source": bool(msg.sim_source_flag)
                }
            }
            self.trace_data.append(record)

            # 满足审计要求：每 50 帧落盘一次
            if len(self.trace_data) % 50 == 0:
                self.save_to_disk()
        except Exception as e:
            self.get_logger().error(f'数据解析失败: {e}')

    def save_to_disk(self):
        with open(self.log_file, 'w') as f:
            json.dump(self.trace_data, f, indent=4)
        self.get_logger().info(f'影子日志已保存：当前共 {len(self.trace_data)} 帧')

def main():
    rclpy.init()
    node = TraceRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.save_to_disk()
    finally:
        rclpy.shutdown()

if __name__ == '__main__':
    main()