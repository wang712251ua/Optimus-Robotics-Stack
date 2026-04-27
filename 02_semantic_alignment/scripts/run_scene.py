import carla
import random
import time

def main():
    client = carla.Client('localhost', 2000)
    client.set_timeout(20.0)
    
    # 1. 加载 Town04 (高速环路)
    world = client.get_world()
    if not world.get_map().name.endswith('Town04'):
        print("正在加载 Town04...")
        world = client.load_world('Town04')
    
    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)

    # 2. 生成主车 (Ego Vehicle) —— 现在由导演负责！
    bp_lib = world.get_blueprint_library()
    ego_bp = bp_lib.filter('model3')[0]
    ego_bp.set_attribute('role_name', 'hero') # 关键标记：设为 hero 方便其他节点寻找
    
    spawn_points = world.get_map().get_spawn_points()
    ego_spawn_point = random.choice(spawn_points)
    ego_vehicle = world.spawn_actor(ego_bp, ego_spawn_point)
    ego_vehicle.set_autopilot(True, tm.get_port())
    print(f"✅ 主车 (Ego) 已生成：{ego_vehicle.type_id}")

    # 3. 在主车附近生成 NPC
    ego_loc = ego_vehicle.get_location()
    nearby_points = [p for p in spawn_points if p.location.distance(ego_loc) < 150 and p != ego_spawn_point]
    random.shuffle(nearby_points)

    for i, point in enumerate(nearby_points[:20]):
        npc_bp = random.choice(bp_lib.filter('vehicle.*'))
        npc = world.try_spawn_actor(npc_bp, point)
        if npc:
            npc.set_autopilot(True, tm.get_port())
            tm.vehicle_percentage_speed_difference(npc, -20.0) 

    print(f"✅ 场景激活：已生成 20 辆 NPC 车辆。")
    
    try:
        while True:
            world.tick() # 驱动同步时钟
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("清理场景中...")
        ego_vehicle.destroy()

if __name__ == '__main__':
    main()