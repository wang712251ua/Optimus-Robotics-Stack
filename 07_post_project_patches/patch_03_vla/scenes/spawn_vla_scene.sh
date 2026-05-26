#!/bin/bash
# spawn_vla_scene.sh
# ==================
# 场景：SUV横停做障碍（体积大，LLM易识别）+ 红色目标车
#
# 布局（俯视）：
#   y轴
#   +7 | 围墙
#   +4 | [obs_suv_1 横停 yaw=90，挡住左侧+中央]
#    0 |
#   -2 |   ← 间隙约2.5m，机器人(1.7m)可通过，必须右转对准
#   -4 | [obs_suv_2 横停 yaw=90，挡住右侧]
#   -7 | 围墙
#      |----+----+----+----+----→ x轴
#      0    3    5         12(红车)
#
# 机器人起点(0,0)面朝+x，必须右转绕过障碍才能到达红车
#
# 用法：
#   bash spawn_vla_scene.sh        # 生成场景
#   bash spawn_vla_scene.sh clear  # 清除场景（需要手动）

WORLD="diff_drive"

# ==============================================================================
# 障碍物1：SUV横停，挡住左侧+中央（y=+3，yaw=90横停占4.25m）
# yaw=90 → orientation: z=0.7071, w=0.7071
# ==============================================================================
ign service -s /world/${WORLD}/create \
--reqtype ignition.msgs.EntityFactory \
--reptype ignition.msgs.Boolean \
--timeout 300 \
--req 'sdf_filename: "https://fuel.gazebosim.org/1.0/openrobotics/models/SUV", name: "obs_suv_1", pose: {position: {x: 5.0, y: 4.5, z: 0.0}, orientation: {w: 0.7071, x: 0.0, y: 0.0, z: 0.7071}}'

echo "✅ obs_suv_1 生成 @ (5.0, 3.0) yaw=90"

# ==============================================================================
# 障碍物2：SUV横停，挡住右侧（y=-4.5，防止机器人贴右墙走捷径）
# ==============================================================================
ign service -s /world/${WORLD}/create \
--reqtype ignition.msgs.EntityFactory \
--reptype ignition.msgs.Boolean \
--timeout 300 \
--req 'sdf_filename: "https://fuel.gazebosim.org/1.0/openrobotics/models/SUV", name: "obs_suv_2", pose: {position: {x: 5.0, y: -4.5, z: 0.0}, orientation: {w: 0.7071, x: 0.0, y: 0.0, z: 0.7071}}'

echo "✅ obs_suv_2 生成 @ (5.0, -4.5) yaw=90"

# ==============================================================================
# 目标：红色掀背车，正面朝向(yaw=0)，x=12居中
# ==============================================================================
ign service -s /world/${WORLD}/create \
--reqtype ignition.msgs.EntityFactory \
--reptype ignition.msgs.Boolean \
--timeout 300 \
--req 'sdf_filename: "https://fuel.gazebosim.org/1.0/OpenRobotics/models/Hatchback%20red", name: "target_car", pose: {position: {x: 12.0, y: 0.0, z: 0.0}, orientation: {w: 0.0, x: 0.0, y: 0.0, z: 1.0}}'

echo "✅ target_car 生成 @ (12.0, 0.0)"

# ==============================================================================
# 备用目标（Hatchback red失败时取消注释）
# ==============================================================================
# ign service -s /world/${WORLD}/create \
# --reqtype ignition.msgs.EntityFactory \
# --reptype ignition.msgs.Boolean \
# --timeout 300 \
# --req 'sdf_filename: "https://fuel.gazebosim.org/1.0/openrobotics/models/SUV", name: "target_car", pose: {position: {x: 12.0, y: 0.0, z: 0.0}, orientation: {w: 0.9239, x: 0.0, y: 0.0, z: 0.3827}}'

echo ""
echo "场景生成完成"
echo "  障碍1: SUV @ (5.0,  3.0) yaw=90 ← 挡左+中"
echo "  障碍2: SUV @ (5.0, -4.5) yaw=90 ← 挡右侧"
echo "  间隙:  y=-2到y=-3附近，机器人需右转通过"
echo "  目标:  红车 @ (12.0, 0.0)"
