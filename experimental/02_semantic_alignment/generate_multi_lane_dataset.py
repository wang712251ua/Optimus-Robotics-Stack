import carla
import time
import os
import random

# 配置
SAVE_DIR = os.path.expanduser('~/Robotics/dataset_v3/')
os.makedirs(SAVE_DIR, exist_ok=True)
NPC_LIST = []

def setup_ego(world):
    """确保英雄车辆存在"""
    hero = next((a for a in world.get_actors().filter('vehicle.*') if a.attributes.get('role_name') == 'hero'), None)
    if not hero:
        print("🚗 未找到 hero，正在生成新车辆...")
        bp = world.get_blueprint_library().find('vehicle.tesla.model3')
        bp.set_attribute('role_name', 'hero')
        spawn_point = random.choice(world.get_map().get_spawn_points())
        hero = world.spawn_actor(bp, spawn_point)
    return hero

def spawn_static_car(world, ego_wp, dist, lane_offset):
    """在指定车道偏置处生成静止障碍物"""
    target_wp = ego_wp.next(dist)[0]
    # 车道变换逻辑
    for _ in range(abs(lane_offset)):
        if lane_offset < 0:
            target_wp = target_wp.get_left_lane()
        else:
            target_wp = target_wp.get_right_lane()
        if not target_wp: return None

    spawn_tf = target_wp.transform
    spawn_tf.location.z += 0.5
    bp = world.get_blueprint_library().find('vehicle.tesla.model3')
    vehicle = world.try_spawn_actor(bp, spawn_tf)
    if vehicle:
        vehicle.apply_control(carla.VehicleControl(hand_brake=True)) # 锁定不移动
        NPC_LIST.append(vehicle)
        return vehicle
    return None

def main():
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    
    hero = setup_ego(world)
    ego_wp = world.get_map().get_waypoint(hero.get_location())

    # 1. 按照你的 [20m, 8m, 12m] 建议生成障碍
    # 中间 20m, 左侧 8m, 右侧 12m
    spawn_static_car(world, ego_wp, 20.0, 0)   # Center
    spawn_static_car(world, ego_wp, 8.0, -1)   # Left
    spawn_static_car(world, ego_wp, 12.0, 1)   # Right

    # 2. 设置相机
    cam_bp = world.get_blueprint_library().find('sensor.camera.rgb')
    cam_bp.set_attribute('image_size_x', '640')
    cam_bp.set_attribute('image_size_y', '480')
    camera = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=2.0, z=1.5)), attach_to=hero)
    
    frames = []
    camera.listen(lambda data: frames.append(data))

    try:
        print(f"✅ 环境就绪，生成了 {len(NPC_LIST)} 个障碍物。开始采集...")
        # 慢速移动 3 秒采集不同视角的图
        for i in range(3):
            hero.apply_control(carla.VehicleControl(throttle=0.3))
            time.sleep(1.0)
            if frames:
                img = frames[-1]
                path = os.path.join(SAVE_DIR, f"multi_lane_{int(time.time())}_{i}.jpg")
                img.save_to_disk(path)
                print(f"📸 采集图片: {path}")
    finally:
        hero.apply_control(carla.VehicleControl(hand_brake=True))
        camera.destroy()
        # 自动清理：不破坏模拟环境
        for npc in NPC_LIST:
            npc.destroy()
        print("🔚 采集完成，环境已清理。")

if __name__ == '__main__':
    main()