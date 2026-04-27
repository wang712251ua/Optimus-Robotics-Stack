import rclpy
from rclpy.node import Node
from optimus_interfaces.msg import OptimusState
from std_msgs.msg import Float32MultiArray, String, Int8MultiArray
from tactile_processor import TactileProcessor
import carla
import math
import numpy as np

class StateBuilderV2(Node):
    def __init__(self):
        super().__init__('state_builder_v2')
        # 1. 严格遵守 10Hz 发布频率 
        self.publisher_ = self.create_publisher(OptimusState, 'optimus_state', 10)
        self.processor = TactileProcessor()

        self.latest_vla_embedding = []
        # 2. 感知数据缓存（异步解耦）
        self.latest_yolo_multi = [] # 格式: [count, cls, x, y, w, h, conf, ...]
        self.latest_vla_grid = [0] * 9 # 九宫格占有状态 
        self.latest_vla_hint = 0       # 枚举型动作暗示

        # 3. 订阅解耦后的感知话题
        self.yolo_sub = self.create_subscription(
            Float32MultiArray, '/perception/yolo_multi_bbox', self.yolo_callback, 10)
        self.vla_grid_sub = self.create_subscription(
            Int8MultiArray, '/perception/vla_grid_occupancy', self.vla_grid_callback, 10)
        
        # 4. 连接 CARLA 物理世界
        self.client = carla.Client('localhost', 2000)
        self.client.set_timeout(10.0)
        self._init_carla()

        self.timer = self.create_timer(0.1, self.timer_callback)
        self.get_logger().info('✅ StateBuilder_v2 已启动 | 模式: 多体感知 + 语义审计')

    def _init_carla(self):
        try:
            self.world = self.client.get_world()
            hero_list = [v for v in self.world.get_actors().filter('vehicle.*') 
                         if v.attributes.get('role_name') == 'hero']
            self.vehicle = hero_list[0] if hero_list else None
        except Exception as e:
            self.get_logger().error(f'CARLA 连接失败: {e}')

    def yolo_callback(self, msg):
        self.latest_yolo_multi = list(msg.data)

    def vla_grid_callback(self, msg):
        if len(msg.data) == 9:
            self.latest_vla_grid = list(msg.data)

    def _get_grid_index(self, x, y):
        """将归一化坐标 (0-1) 映射到 0-8 的九宫格索引"""
        col = int(x * 3)
        row = int(y * 3)
        col = max(0, min(2, col))
        row = max(0, min(2, row))
        return row * 3 + col

    def timer_callback(self):
        if self.vehicle is None: return
        
        msg = OptimusState()
        
        # --- A 类：Observation Fields (物理底座) ---
        # 提取速度与航向
        v = self.vehicle.get_velocity()
        msg.robot_velocity = float(math.sqrt(v.x**2 + v.y**2 + v.z**2))
        msg.robot_heading = self.vehicle.get_transform().rotation.yaw

        # 填充多体感知数据 
        msg.yolo_multi_data = self.latest_yolo_multi

        # 快捷方式：将最近的目标填充到旧字段（宪法兼容性）
        if self.latest_yolo_multi and self.latest_yolo_multi[0] > 0:
            # 偏移量说明: count(0), cls(1), x(2), y(3), w(4), h(5), conf(6)
            msg.bbox_relative_position = [self.latest_yolo_multi[2], self.latest_yolo_multi[3], 0.0]
            msg.bbox_size = [self.latest_yolo_multi[4], self.latest_yolo_multi[5], 0.0]
        else:
            msg.bbox_relative_position = [0.0, 0.0, 0.0]
            msg.bbox_size = [0.0, 0.0, 0.0]
        
        # 暂时填入模拟的原始触觉数据，后续可接入实际传感器 Topic
        dummy_imu = [0.0, 0.0, 9.8] 
        dummy_baro = 165.0
        msg.tactile_embedding = self.processor.process(dummy_imu, dummy_baro)

        msg.collision_proximity_flag = False
        msg.depth_or_distance = 0.0 # 预留字段

        # --- B 类：Supervision / Target Fields (RL 隔离，仅用于 World Model/反思) ---
        # [红线：此处数据严禁进入 RL 的 Observation 输入]
        msg.depth_prediction_target = [0.0] * 5 # 模拟 5 个方向的深度标签
        msg.intrinsic_reward = 0.0 # DeepSeek 影子进化奖励位 [cite: 5, 8]

        # --- C 类：Metadata / Context Fields (语义审计) ---
        msg.instruction_id = 1
        msg.vla_grid_occupancy = self.latest_vla_grid
        msg.sim_source_flag = True
        msg.instruction_embedding = self.latest_vla_embedding # 预留

        # [核心：双轨对齐审计]
        # 将 YOLO 发现的最近障碍物映射到九宫格，与 VLA 结果对比
        # NOTE: Phase2 simplification: only first object audited.
        # Multi-object audit will be implemented in Phase3.
        if self.latest_yolo_multi and self.latest_yolo_multi[0] > 0:
            y_x, y_y = msg.bbox_relative_position[0], msg.bbox_relative_position[1]
            grid_idx = self._get_grid_index(y_x, y_y)
            
            # 将对比结果存入 meta 插槽的前几位，供 DeepSeek 影子反思 
            # slot[0]: 物理-语义一致性标志 (1.0 为一致, -1.0 为物理有/语义无)
            if self.latest_vla_grid[grid_idx] == 1:
                msg.meta_instruction_slot[0] = 1.0 
            else:
                msg.meta_instruction_slot[0] = -1.0 # 语义漏检，需重点反思

        self.publisher_.publish(msg)

def main():
    rclpy.init()
    node = StateBuilderV2()
    try:
        rclpy.spin(node)
    except Exception as e:
        print(f"运行异常: {e}")
    finally:
        rclpy.shutdown()

if __name__ == '__main__':
    main()