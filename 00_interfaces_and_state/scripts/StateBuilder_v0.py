import rclpy
from rclpy.node import Node
from optimus_interfaces.msg import OptimusState
import carla
import time

class StateBuilder(Node):
    def __init__(self):
        super().__init__('state_builder_v0')
        self.publisher_ = self.create_publisher(OptimusState, 'optimus_state', 10)
        
        # 1. 增强连接容错
        self.get_logger().info('正在连接 CARLA 服务器 (localhost:2000)...')
        self.client = carla.Client('localhost', 2000)
        
        # 将超时增加到 30 秒，给地图加载留出空间
        self.client.set_timeout(30.0) 
        
        try:
            self.world = self.client.get_world()
            self.get_logger().info('成功获取 CARLA 世界！')
            
            # 2. 检查是否有车，如果没有则刷出一辆
            vehicles = self.world.get_actors().filter('vehicle.*')
            if len(vehicles) > 0:
                self.vehicle = vehicles[0]
            else:
                self.get_logger().info('未发现车辆，正在生成测试车...')
                bp = self.world.get_blueprint_library().filter('model3')[0]
                spawn_point = self.world.get_map().get_spawn_points()[0]
                self.vehicle = self.world.spawn_actor(bp, spawn_point)
            
            # 3. 启动定时器 (10Hz)
            self.timer = self.create_timer(0.1, self.timer_callback)
            
        except Exception as e:
            self.get_logger().error(f'连接失败: {str(e)}')
            raise e

    def timer_callback(self):
        msg = OptimusState()
        v = self.vehicle.get_velocity()
        speed = (v.x**2 + v.y**2 + v.z**2)**0.5
        
        # 填充数据宪法 A 类字段
        msg.robot_velocity = float(speed)
        self.publisher_.publish(msg)
        self.get_logger().info(f'发布中... 速度: {speed:.2f} m/s')

def main():
    rclpy.init()
    try:
        node = StateBuilder()
        rclpy.spin(node)
    except Exception:
        pass
    finally:
        rclpy.shutdown()

if __name__ == '__main__':
    main()