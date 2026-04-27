import carla
import random
import time

def main():
    # 1. 连接 CARLA
    client = carla.Client('localhost', 2000)
    client.set_timeout(20.0)
    
    try:
        # 2. 检查并加载地图 Town04 (高速公路/环路)
        world = client.get_world()
        if not world.get_map().name.endswith('Town04'):
            print("正在切换到 Town04 (高速公路场景)...")
            world = client.load_world('Town04')
        
        # 3. 设置流量管理器 (Traffic Manager)
        tm = client.get_trafficmanager(8000)
        tm.set_global_distance_to_leading_vehicle(2.5)
        # 4-bit 协议提示：为了节省仿真开销，我们可以限制同步模式
        # tm.set_synchronous_mode(True) 

        # 4. 产生 NPC 车辆
        blueprints = world.get_blueprint_library().filter('vehicle.*')
        spawn_points = world.get_map().get_spawn_points()
        random.shuffle(spawn_points)

        actors = []
        count = 0
        target_count = 30 # 在 T4 上建议先跑 30 辆，观察显存

        print(f"正在生成 {target_count} 辆 NPC...")
        for i in range(target_count):
            if i >= len(spawn_points):
                break
            bp = random.choice(blueprints)
            # 随机颜色以增加 YOLO 的泛化难度
            if bp.has_attribute('color'):
                color = random.choice(bp.get_attribute('color').recommended_values)
                bp.set_attribute('color', color)
            
            actor = world.try_spawn_actor(bp, spawn_points[i])
            if actor:
                actor.set_autopilot(True, tm.get_port())
                actors.append(actor)
                count += 1

        print(f"✅ 成功生成 {count} 辆 NPC。环境已就绪。")
        
        # 保持脚本运行，否则 NPC 会消失
        while True:
            time.sleep(10)

    except Exception as e:
        print(f"❌ 运行失败: {e}")
    finally:
        # 退出时清理（可选，通常我们希望 NPC 留着）
        # for actor in actors:
        #     actor.destroy()
        pass

if __name__ == '__main__':
    main()