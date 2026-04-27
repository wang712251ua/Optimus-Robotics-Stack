cmake_minimum_required(VERSION 3.8)
project(optimus_interfaces)

# 查找消息生成工具
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)

# 注册并编译 OptimusState.msg
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/OptimusState.msg"
)

ament_package()
