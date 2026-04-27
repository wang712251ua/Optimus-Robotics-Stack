import carla
import time
import os
import numpy as np
from PIL import Image

# 配置区
SAVE_DIR = os.path.expanduser('~/Robotics/debug_vision/')
os.makedirs(SAVE_DIR, exist_ok=True)
BLOCKER_DIST = 8.0  # 8米，确保能在 640x480 画面中清晰占据中心

def get_hero(world):
    for actor in world.get_actors().filter('vehicle.*'):
        if actor.attributes.get('role_name') == 'hero':
            return actor
    return None

def save_frame(image, name):
    array = np.frombuffer(image.raw_data, dtype=np.uint8)
    array = array.reshape((image.height, image.width, 4))
    rgb_img = array[:, :, :3][:, :, ::-1] # BGRA to RGB
    path = os.path.join(SAVE_DIR, f"{name}.jpg")
    Image.fromarray(rgb_img).save(path)
    print(f"📸 已保存图像: {path}")

def main():
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    
    # 1. 锁定 Ego
    hero = get_hero(world)
    if not hero:
        print("❌ 未找到 hero 车辆，请先运行 run_scene.py")
        return

    # 2. 挂载测试相机
    bp = world.get_blueprint_library().find('sensor.camera.rgb')
    bp.set_attribute('image_size_x', '640')
    bp.set_attribute('image_size_y', '480')
    # 视角略微向下，对准路面
    cam_tf = carla.Transform(carla.Location(x=2.0, z=1.5), carla.Rotation(pitch=-10))
    camera = world.spawn_actor(bp, cam_tf, attach_to=hero)
    
    current_frame = []
    camera.listen(lambda data: current_frame.append(data))
    
    try:
        # A. 拍摄“空旷路面”
        time.sleep(2)
        if current_frame:
            save_frame(current_frame[-1], "1_clear")
        
        # B. 生成路障
        ego_wp = world.get_map().get_waypoint(hero.get_location())
        next_wps = ego_wp.next(BLOCKER_DIST)
        if not next_wps:
            print("⚠️ 无法获取前方路点")
            return

        spawn_tf = next_wps[0].transform
        spawn_tf.location.z += 0.5
        obs_bp = world.get_blueprint_library().find('vehicle.tesla.model3')
        obstacle = world.try_spawn_actor(obs_bp, spawn_tf)
        
        if obstacle:
            obstacle.apply_control(carla.VehicleControl(hand_brake=True))
            print(f"✅ 障碍物已放置于前方 {BLOCKER_DIST} 米")
            # C. 拍摄“有障碍物”
            time.sleep(2)
            if current_frame:
                save_frame(current_frame[-1], "2_obstacle")
            
            time.sleep(2)
            obstacle.destroy()
            print("🗑️ 障碍物已清理")
        else:
            print("❌ 障碍物生成失败（可能位置重叠）")

    finally:
        camera.stop()
        camera.destroy()
        print("🔚 测试结束")

if __name__ == '__main__':
    main()