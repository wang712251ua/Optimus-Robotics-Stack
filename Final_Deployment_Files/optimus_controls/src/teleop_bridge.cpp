#include <memory>
#include <chrono>
#include <termios.h>
#include <unistd.h>
#include <fcntl.h>
#include <iostream>
#include "rclcpp/rclcpp.hpp"
#include "geometry_msgs/msg/twist.hpp"

// ==============================================================================
// teleop_bridge.cpp
// 键盘控制版本，用于采集有训练价值的走位数据
//
// 操作键：
//   W / S：前进 / 后退
//   A / D：左转 / 右转
//   Q / E：左前斜线 / 右前斜线（蛇形绕桩用）
//   空格：紧急停止（模拟避障急停）
//   X：停止并退出
//
// 速度档位（数字键）：
//   1：慢速  linear=0.3  angular=0.5  （精细绕桩）
//   2：中速  linear=0.6  angular=0.8  （正常避障，默认）
//   3：快速  linear=1.0  angular=1.0  （激进避障）
//
// 数据采集建议：
//   慢速档：蛇形绕桩，横向平移
//   中速档：接近后撤离，常规避障
//   快速档：激进避障，紧急转向
// ==============================================================================

using namespace std::chrono_literals;

// 速度档位配置
struct SpeedProfile {
    double linear;
    double angular;
    std::string name;
};

const SpeedProfile PROFILES[] = {
    {0.3, 0.5, "慢速"},   // 档位1
    {0.6, 0.8, "中速"},   // 档位2
    {1.0, 1.0, "快速"}    // 档位3
};

// 非阻塞键盘读取
class KeyboardReader {
public:
    KeyboardReader() {
        tcgetattr(STDIN_FILENO, &old_term_);
        struct termios new_term = old_term_;
        new_term.c_lflag &= ~(ICANON | ECHO);
        new_term.c_cc[VMIN]  = 0;
        new_term.c_cc[VTIME] = 0;
        tcsetattr(STDIN_FILENO, TCSANOW, &new_term);
        fcntl(STDIN_FILENO, F_SETFL, O_NONBLOCK);
    }
    ~KeyboardReader() {
        tcsetattr(STDIN_FILENO, TCSANOW, &old_term_);
    }
    int read_key() {
        char c;
        if (::read(STDIN_FILENO, &c, 1) == 1) return (int)c;
        return -1;
    }
private:
    struct termios old_term_;
};


class TeleopBridge : public rclcpp::Node {
public:
    TeleopBridge() : Node("teleop_bridge"),
                     profile_idx_(1),   // 默认中速
                     current_linear_(0.0),
                     current_angular_(0.0),
                     running_(true)
    {
        publisher_ = this->create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);

        // 10Hz控制循环
        timer_ = this->create_wall_timer(
            100ms, std::bind(&TeleopBridge::timer_callback, this));

        print_help();
        RCLCPP_INFO(this->get_logger(),
            "✅ 键盘控制桥接已启动 | 档位: %s | linear=%.1f angular=%.1f",
            PROFILES[profile_idx_].name.c_str(),
            PROFILES[profile_idx_].linear,
            PROFILES[profile_idx_].angular);
    }

    bool is_running() const { return running_; }

private:
    void timer_callback() {
        int key = kb_reader_.read_key();

        double lin = PROFILES[profile_idx_].linear;
        double ang = PROFILES[profile_idx_].angular;

        bool key_pressed = true;

        switch (key) {
            // ── 运动控制 ──────────────────────────────
            case 'w': case 'W':
                current_linear_  =  lin;
                current_angular_ =  0.0;
                break;
            case 's': case 'S':
                current_linear_  = -lin;
                current_angular_ =  0.0;
                break;
            case 'a': case 'A':
                current_linear_  =  0.0;
                current_angular_ =  ang;
                break;
            case 'd': case 'D':
                current_linear_  =  0.0;
                current_angular_ = -ang;
                break;

            // ── 斜线走位（蛇形绕桩核心）──────────────
            case 'q': case 'Q':
                current_linear_  =  lin * 0.7;
                current_angular_ =  ang * 0.7;
                break;
            case 'e': case 'E':
                current_linear_  =  lin * 0.7;
                current_angular_ = -ang * 0.7;
                break;

            // ── 停止 ──────────────────────────────────
            case ' ':
                current_linear_  = 0.0;
                current_angular_ = 0.0;
                RCLCPP_INFO(this->get_logger(), "⏹ 紧急停止");
                break;
            case 'x': case 'X':
                current_linear_  = 0.0;
                current_angular_ = 0.0;
                running_ = false;
                RCLCPP_INFO(this->get_logger(), "👋 退出");
                break;

            // ── 档位切换 ──────────────────────────────
            case '1':
                profile_idx_ = 0;
                RCLCPP_INFO(this->get_logger(), "档位: %s",
                    PROFILES[profile_idx_].name.c_str());
                break;
            case '2':
                profile_idx_ = 1;
                RCLCPP_INFO(this->get_logger(), "档位: %s",
                    PROFILES[profile_idx_].name.c_str());
                break;
            case '3':
                profile_idx_ = 2;
                RCLCPP_INFO(this->get_logger(), "档位: %s",
                    PROFILES[profile_idx_].name.c_str());
                break;

            default:
                key_pressed = false;
                // 无键按下时自然减速（模拟真实操控手感）
                current_linear_  *= 0.85;
                current_angular_ *= 0.85;
                // 速度极小时归零，防止浮点漂移
                if (std::abs(current_linear_)  < 0.01) current_linear_  = 0.0;
                if (std::abs(current_angular_) < 0.01) current_angular_ = 0.0;
                break;
        }

        auto msg = geometry_msgs::msg::Twist();
        msg.linear.x  = current_linear_;
        msg.angular.z = current_angular_;
        publisher_->publish(msg);

        // 有按键时打印状态（降低日志频率）
        if (key_pressed && key != -1) {
            RCLCPP_INFO(this->get_logger(),
                "linear=%.2f angular=%.2f | 档位=%s",
                current_linear_, current_angular_,
                PROFILES[profile_idx_].name.c_str());
        }
    }

    void print_help() {
        std::cout << "\n========================================\n"
                  << "  键盘控制 | 数据采集走位指南\n"
                  << "========================================\n"
                  << "  W/S   前进/后退\n"
                  << "  A/D   左转/右转\n"
                  << "  Q/E   左前/右前斜线（蛇形绕桩）\n"
                  << "  空格  紧急停止\n"
                  << "  1/2/3 慢速/中速/快速档\n"
                  << "  X     停止退出\n"
                  << "----------------------------------------\n"
                  << "  采集建议：\n"
                  << "  1档 慢速 → 蛇形绕桩、横向平移\n"
                  << "  2档 中速 → 接近后撤离、常规避障\n"
                  << "  3档 快速 → 激进避障、紧急转向\n"
                  << "========================================\n\n";
    }

    rclcpp::TimerBase::SharedPtr timer_;
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr publisher_;
    KeyboardReader kb_reader_;

    int    profile_idx_;
    double current_linear_;
    double current_angular_;
    bool   running_;
};


int main(int argc, char * argv[]) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<TeleopBridge>();
    while (rclcpp::ok() && node->is_running()) {
        rclcpp::spin_some(node);
    }
    rclcpp::shutdown();
    return 0;
}
