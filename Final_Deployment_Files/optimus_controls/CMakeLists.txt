cmake_minimum_required(VERSION 3.8)
project(optimus_controls)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(nav_msgs REQUIRED)  # Phase4临时添加，用于odom闭环圆周采集
find_package(geometry_msgs REQUIRED)
# =========================================================================
# 2. 核心构建指令 (请插入在此处)
# =========================================================================

# 定义可执行文件及其源文件路径
add_executable(teleop_bridge src/teleop_bridge.cpp)

# 链接 ROS 2 依赖库
# ament_target_dependencies(teleop_bridge rclcpp geometry_msgs)
ament_target_dependencies(teleop_bridge rclcpp geometry_msgs nav_msgs)  # nav_msgs: Phase4临时

# 安装可执行文件到 lib 目录，以便 ros2 run 命令可以找到它
install(TARGETS
  teleop_bridge
  DESTINATION lib/${PROJECT_NAME}
)

# Python脚本（单独用PROGRAMS）
install(PROGRAMS
  src/gz_yolo_perception_node_v2.py
  src/lidar_processor.py
  src/vla_grid_node.py
  src/vla_grid_node_gz.py
  src/yolo_multi_perception_node.py
  src/tactile_processor.py
  DESTINATION lib/${PROJECT_NAME}
)

# =========================================================================
if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
