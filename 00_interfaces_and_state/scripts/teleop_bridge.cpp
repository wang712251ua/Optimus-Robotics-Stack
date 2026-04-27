#include <memory>
#include <chrono>
#include "rclcpp/rclcpp.hpp"
#include "geometry_msgs/msg/twist.hpp"

using namespace std::chrono_literals;

class TeleopBridge : public rclcpp::Node {
public:
  TeleopBridge() : Node("teleop_bridge") {
    // 发布到 Gazebo 机器人监听的话题 (通常是 /cmd_vel)
    publisher_ = this->create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);
    
    // 创建 10Hz 的控制循环，确保控制稳定性
    timer_ = this->create_wall_timer(100ms, std::bind(&TeleopBridge::timer_callback, this));
    RCLCPP_INFO(this->get_logger(), "Gazebo C++ 控制桥接已启动，正在发送测试指令...");
  }

private:
  void timer_callback() {
    auto message = geometry_msgs::msg::Twist();
    message.linear.x = 0.5;  // 前进速度 0.5 m/s
    message.angular.z = 0.1; // 微弱转向
    publisher_->publish(message);
  }
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr publisher_;
};

int main(int argc, char * argv[]) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<TeleopBridge>());
  rclcpp::shutdown();
  return 0;
}