"""
run_scene_stress.py - 极端条件场景导演（Waypoint 修复版）
修复：使用 waypoint.next() 沿路网生成障碍，保证生成成功
参考：run_demo_final_aggressive.py 的 spawn_dynamic_blocker 逻辑
用法：
  终端1: python3 run_scene_stress.py（本脚本，不生成 hero）
  前提：已有 run_scene.py 生成的 hero 车辆在运行
"""
import carla
import random
import time

CARLA_HOST     = 'localhost'
CARLA_PORT     = 2000
BLOCKER_DIST   = 10.0   # 在 ego 前方多少米生成（沿路网）
BLOCK_DURATION = 12.0   # 障碍停留秒数
CYCLE_INTERVAL = 4.0    # 间隔秒数
CYCLES         = 20     # 循环次数

def get_hero(world):
    for actor in world.get_actors().filter('vehicle.*'):
        if actor.attributes.get('role_name') == 'hero':
            return actor
    return None

def spawn_blocker(world, ego, bp_lib):
    """
    沿路网在 ego 前方生成静止障碍
    参考 run_demo_final_aggressive.py 的 waypoint 方法
    """
    ego_loc = ego.get_location()
    ego_wp  = world.get_map().get_waypoint(ego_loc)
    next_wps = ego_wp.next(BLOCKER_DIST)

    if not next_wps:
        print("⚠️ 找不到前方路点，跳过本轮")
        return None

    spawn_tf = next_wps[0].transform
    spawn_tf.location.z += 0.5  # 略微抬高避免地面碰撞

    # 只选 4 轮车，参考原始脚本的处理方式
    all_vehicles = list(bp_lib.filter('vehicle.*'))
    cars_only    = [x for x in all_vehicles
                    if int(x.get_attribute('number_of_wheels')) == 4]
    bp = random.choice(cars_only if cars_only else all_vehicles)

    blocker = world.try_spawn_actor(bp, spawn_tf)
    if blocker:
        # 手刹静止
        blocker.apply_control(carla.VehicleControl(hand_brake=True))
        print(f"✅ 障碍已生成 | 距离:{BLOCKER_DIST}m | 类型:{bp.id.split('.')[-1]}")
    else:
        print("❌ 生成失败（位置仍被占用），跳过本轮")
    return blocker

def main():
    client = carla.Client(CARLA_HOST, CARLA_PORT)
    client.set_timeout(10.0)
    world  = client.get_world()

    # 等待 hero 车辆（由 run_scene.py 生成）
    print("⏳ 等待 hero 车辆...")
    hero = None
    while hero is None:
        hero = get_hero(world)
        if hero is None:
            time.sleep(1)
    print(f"✅ 找到 hero: {hero.type_id}\n")

    blocker       = None
    success_count = 0

    try:
        for i in range(CYCLES):
            print(f"\n{'='*40}")
            print(f"第 {i+1}/{CYCLES} 轮 | 目标距离: {BLOCKER_DIST}m")

            # 清理上一轮障碍
            if blocker and blocker.is_alive:
                blocker.destroy()
                blocker = None

            blocker = spawn_blocker(world, hero, world.get_blueprint_library())

            if blocker:
                success_count += 1
                print(f"⏳ 障碍停留 {BLOCK_DURATION} 秒，等待 VLA 采样...")
                time.sleep(BLOCK_DURATION)
                blocker.destroy()
                blocker = None
                print("🗑️ 障碍已销毁")
            else:
                print("⏭️ 跳过本轮")

            if i < CYCLES - 1:
                print(f"⏳ 等待 {CYCLE_INTERVAL} 秒...")
                time.sleep(CYCLE_INTERVAL)

    except KeyboardInterrupt:
        print("\n⚠️ 用户中断")
    finally:
        if blocker and blocker.is_alive:
            try:
                blocker.destroy()
            except Exception:
                pass
        print(f"\n✅ 完成 | 成功生成: {success_count}/{CYCLES} 轮")

if __name__ == '__main__':
    main()
