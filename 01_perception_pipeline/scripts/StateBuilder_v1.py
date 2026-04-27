import rclpy
from rclpy.node import Node
from optimus_interfaces.msg import OptimusState
# 直接从同级目录导入处理器
from tactile_processor import TactileProcessor
import carla
import math
# import time # 为phase1 测试

class StateBuilderV1(Node):
    def __init__(self):
        super().__init__('state_builder_v1')
        # 遵循 10Hz 发布频率宪法
        self.publisher_ = self.create_publisher(OptimusState, 'optimus_state', 10)
        self.processor = TactileProcessor()
        
        self.get_logger().info('正在连接 CARLA (Phase 1 状态宪法模式)...')
        self.client = carla.Client('localhost', 2000)
        self.client.set_timeout(10.0) 
        
        try:
            self.world = self.client.get_world()
            # 恢复 Phase 0 的检查逻辑
            vehicles = self.world.get_actors().filter('vehicle.*')
            if len(vehicles) > 0:
                self.vehicle = vehicles[0]
                self.get_logger().info('已连接到现有车辆')
            else:
                self.get_logger().info('未发现车辆，正在根据 Phase 1 协议生成测试车...')
                # 使用默认蓝图生成
                bp = self.world.get_blueprint_library().filter('model3')[0]
                spawn_point = self.world.get_map().get_spawn_points()[0]
                self.vehicle = self.world.spawn_actor(bp, spawn_point)
            
            self.timer = self.create_timer(0.1, self.timer_callback)
        except Exception as e:
            self.get_logger().error(f'CARLA 初始化失败: {str(e)}')

    def timer_callback(self):
        msg = OptimusState()
        
        # --- Phase 1 物理闭环最小验证 (临时) ---
        # import carla
        # control = carla.VehicleControl(throttle=0.3, steer=0.0)
        # self.vehicle.apply_control(control)
        # ----------------------------------------

        # 获取基础物理状态
        transform = self.vehicle.get_transform()
        v = self.vehicle.get_velocity()
        speed = math.sqrt(v.x**2 + v.y**2 + v.z**2)
        
        # --- A 类：Observation Fields (RL 策略可见) ---
        msg.robot_velocity = float(speed)
        msg.robot_heading = transform.rotation.yaw
        # 暂时填入模拟的原始触觉数据，后续可接入实际传感器 Topic
        dummy_imu = [0.0, 0.0, 9.8] 
        dummy_baro = 165.0
        msg.tactile_embedding = self.processor.process(dummy_imu, dummy_baro)

        # 为phase1 测试
        # t = time.time()
        # # 模拟震动：在 165.0 基础上加入微小波动
        # dummy_baro = 165.0 + 0.5 * math.sin(t * 10) 
        # dummy_imu = [0.1 * math.cos(t), 0.1 * math.sin(t), 9.8]
        # msg.tactile_embedding = self.processor.process(dummy_imu, dummy_baro)

        msg.collision_proximity_flag = False
        msg.depth_or_distance = 0.0 # 预留字段

        # --- B 类：Supervision / Target Fields (RL 隔离，仅用于 World Model/反思) ---
        # [红线：此处数据严禁进入 RL 的 Observation 输入]
        msg.depth_prediction_target = [0.0] * 5 # 模拟 5 个方向的深度标签
        msg.intrinsic_reward = 0.0 # DeepSeek 影子进化奖励位 [cite: 5, 8]

        # --- C 类：Metadata / Context Fields (DeepSeek 接口) ---
        msg.instruction_id = 1
        msg.sim_source_flag = True # 标识当前为仿真环境数据 [cite: 5]
        msg.vla_intent_t = "IDLE_STATIONARY" # 供 DeepSeek 反思的意图标签 
        msg.meta_instruction_slot = [0.0] * 128 # 预留 128 维逻辑修正插槽 [cite: 5, 8]

        self.publisher_.publish(msg)

def main():
    rclpy.init()
    try:
        node = StateBuilderV1()
        rclpy.spin(node)
    except Exception as e:
        print(f"节点运行异常: {e}")
    finally:
        rclpy.shutdown()

if __name__ == '__main__':
    main()