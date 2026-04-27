#!/bin/bash
# 启动所有感知节点（eval用）

WS=~/Robotics/agi_robot_ws
SRC=$WS/src/optimus_controls/src
IFACE=$WS/src/optimus_interfaces/src

source /opt/ros/humble/setup.bash
source $WS/install/setup.bash

echo "启动 ros_gz_bridge..."
ros2 run ros_gz_bridge parameter_bridge \
  '/model/vehicle_blue/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist' \
  '/model/vehicle_blue/odometry@nav_msgs/msg/Odometry[ignition.msgs.Odometry' \
  '/lidar/points@sensor_msgs/msg/PointCloud2[ignition.msgs.PointCloudPacked' \
  '/rgbd_camera/image@sensor_msgs/msg/Image[gz.msgs.Image' \
  '/rgbd_camera/depth_image@sensor_msgs/msg/Image[gz.msgs.Image' \
  '/world/diff_drive/pose/info@tf2_msgs/msg/TFMessage[ignition.msgs.Pose_V' \
  '--ros-args' '-r' '/model/vehicle_blue/cmd_vel:=/cmd_vel' &

sleep 3
echo "启动感知节点..."
python3 $SRC/gz_yolo_perception_node_v2.py &
python3 $SRC/vla_grid_node_gz.py &
python3 $SRC/tactile_processor.py &
ros2 run optimus_controls lidar_processor.py &
python3 $IFACE/state_builder_v4.py &

echo "等待节点就绪..."
sleep 10
echo "✅ 所有节点已启动，可以运行 eval_il.py"