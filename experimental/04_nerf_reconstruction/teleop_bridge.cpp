#include <memory>
#include <chrono>
#include <termios.h>
#include <unistd.h>
#include <fcntl.h>
#include <iostream>
#include <cmath>
#include <string>
#include "rclcpp/rclcpp.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "std_msgs/msg/bool.hpp"

// ==============================================================================
// teleop_bridge_phase4.cpp
// 在原版基础上新增：
//   C 键     — 切换自动圆周模式（odom闭环）
//   N 键     — 切换圆周参数组（Round 1→2→3→4）
//   T 键     — 触发单张图片保存（手动采集时用）
//
// 圆周模式说明：
//   车必须先手动开到距消防车目标半径处，按C启动。
//   odom闭环控制维持圆周，消防车固定在世界原点(0,0)。
//   采集触发：每旋转约0.9度自动发布 /capture_trigger topic。
//
// 四轮采集参数（按N切换）：
//   Round1: r=6m, z=0.5m（标准视角，sdf默认）
//   Round2: r=4m, z=0.5m（近距离，需手动移车）
//   Round3: r=6m, z=1.2m（高视角，需修改sdf相机z后重启）
//   Round4: r=8m, z=0.5m（远距离，需手动移车）
// ==============================================================================

using namespace std::chrono_literals;

// ── 速度档位（原版保留）──────────────────────────────────────────────────────
struct SpeedProfile {
    double linear;
    double angular;
    std::string name;
};
const SpeedProfile PROFILES[] = {
    {0.3, 0.5, "慢速"},
    {0.6, 0.8, "中速"},
    {1.0, 1.0, "快速"}
};

// ── 圆周采集参数（新增）──────────────────────────────────────────────────────
struct CircleProfile {
    double radius;       // 目标半径 (m)
    double angular_vel;  // 目标角速度 (rad/s)，逆时针为正
    double linear_vel;   // 对应线速度 = radius * angular_vel
    std::string name;
};
// const CircleProfile CIRCLE_PROFILES[] = {
//     {7.0, -0.15, 7.0 * 0.15, "Round1 r=7m标准"},
//     {6.0, -0.20, 6.0 * 0.20, "Round2 r=6m近距"},
//     {7.0, -0.15, 7.0 * 0.15, "Round3 r=7m高视角"},
//     {9.0, -0.12, 9.0 * 0.12, "Round4 r=9m远距"},
//     {7.0, 0.0,  0.0,       "Round5 手动自由"},
//     {7.0, 0.0,  0.0,       "Round6 手动自由"},
// };
const CircleProfile CIRCLE_PROFILES[] = {
    {7.0,  0.086, 0.6, "Round1 r=7.0m标准"}, 
    {6.0,  0.100, 0.6, "Round2 r=6.0m近距"}, // 稍微调大到 6m，更安全
    {7.0,  0.086, 0.6, "Round3 r=7.0m高视角"},
    {9.0,  0.067, 0.6, "Round4 r=9.0m远距"},
    {0.0,  0.0,   0.0, "Round5 手动模式"},    // 半径设为 0 作为标记
    {0.0,  0.0,   0.0, "Round6 手动模式"}
};
const int N_CIRCLE_PROFILES = 6;

// 每旋转多少弧度采一帧（0.9度 ≈ 0.0157 rad → 约400帧/圈）
const double CAPTURE_INTERVAL_RAD = 0.0157;

// ── 键盘读取（原版保留）──────────────────────────────────────────────────────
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

// ── 主节点 ────────────────────────────────────────────────────────────────────
class TeleopBridge : public rclcpp::Node {
public:
    TeleopBridge() : Node("teleop_bridge"),
                     profile_idx_(1),
                     circle_profile_idx_(0),
                     current_linear_(0.0),
                     current_angular_(0.0),
                     running_(true),
                     circle_mode_(false),
                     // odom状态
                     odom_ready_(false),
                     robot_x_(0.0), robot_y_(0.0), robot_yaw_(0.0),
                     // 采集状态
                     last_capture_angle_(0.0),
                     total_captures_(0),
                     angle_accumulated_(0.0)
    {
        // 发布 cmd_vel
        cmd_pub_ = this->create_publisher<geometry_msgs::msg::Twist>("/cmd_vel", 10);

        // 发布采集触发信号（capture_node.py订阅此topic保存图片）
        capture_pub_ = this->create_publisher<std_msgs::msg::Bool>("/capture_trigger", 10);

        // 订阅 odom
        odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
            "/model/vehicle_blue/odometry", 10,
            std::bind(&TeleopBridge::odom_callback, this, std::placeholders::_1));

        // 10Hz控制循环
        timer_ = this->create_wall_timer(
            100ms, std::bind(&TeleopBridge::timer_callback, this));

        print_help();
        RCLCPP_INFO(this->get_logger(), "✅ Phase4采集控制已启动");
    }

    bool is_running() const { return running_; }

private:
    // ── odom回调：提取位置和yaw ──────────────────────────────────────────────
    void odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg) {
        robot_x_ = msg->pose.pose.position.x;
        robot_y_ = msg->pose.pose.position.y;

        // 四元数转yaw
        double qx = msg->pose.pose.orientation.x;
        double qy = msg->pose.pose.orientation.y;
        double qz = msg->pose.pose.orientation.z;
        double qw = msg->pose.pose.orientation.w;
        robot_yaw_ = std::atan2(2.0*(qw*qz + qx*qy), 1.0 - 2.0*(qy*qy + qz*qz));

        odom_ready_ = true;
    }

    // ── 圆周闭环控制 ─────────────────────────────────────────────────────────
    void circle_control() {
    if (!odom_ready_) return;
    const CircleProfile& cp = CIRCLE_PROFILES[circle_profile_idx_];

    // 如果切到了手动档 (radius == 0)，立即强制退出圆周模式，切回手动
    if (cp.radius < 0.1) {
        circle_mode_ = false; 
        RCLCPP_INFO(this->get_logger(), "模式自动切换：检测到手动档，已关闭 PID 闭环");
        return; 
    }

    double cur_r = std::sqrt(robot_x_*robot_x_ + robot_y_*robot_y_);
    double cur_angle = std::atan2(robot_y_, robot_x_);  // 车在圆上的角度
    double r_error = cur_r - cp.radius;
    double v = cp.linear_vel;
    double r_kp = 0.25; 
    double w = cp.angular_vel + (r_kp * r_error);

    w = std::max(0.01, std::min(w, 0.4));
    // 将上限从 1.5 下调至 0.8 或 1.0
    v = std::max(0.1, std::min(v, 1.0));

    auto msg = geometry_msgs::msg::Twist();
    msg.linear.x  = v;
    msg.angular.z = w;
    cmd_pub_->publish(msg);

    // 采集触发逻辑保持不变...

    // void circle_control() {
    //     if (!odom_ready_) {
    //         RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 2000,
    //             "等待odom数据...");
    //         return;
    //     }

    //     const CircleProfile& cp = CIRCLE_PROFILES[circle_profile_idx_];

    //     // 当前车到原点的距离和方位角
    //     double cur_r     = std::sqrt(robot_x_*robot_x_ + robot_y_*robot_y_);
    //     double cur_angle = std::atan2(robot_y_, robot_x_);  // 车在圆上的角度

    //     // 半径误差：正值表示太远，负值表示太近
    //     double r_error = cur_r - cp.radius;

    //     // 基础线速度和角速度
    //     double v = cp.linear_vel;
    //     double w = cp.angular_vel;

    //     // 半径闭环修正：半径偏差 → 微调线速度
    //     // 太远(r_error>0)：稍微减速让圆弧收紧
    //     // 太近(r_error<0)：稍微加速让圆弧扩大
    //     double r_kp = 0.3;
    //     v = v - r_kp * r_error;
    //     v = std::max(0.1, std::min(v, 1.5));  // 限幅

    //     // 发布控制命令
    //     auto msg = geometry_msgs::msg::Twist();
    //     msg.linear.x  = v;
    //     msg.angular.z = w;
    //     cmd_pub_->publish(msg);

        // ── 采集触发逻辑 ────────────────────────────────────────────────────
        // 计算自上次采集以来的角度变化
        double delta_angle = cur_angle - last_capture_angle_;

        // 处理角度跳变（-pi到pi）
        if (delta_angle > M_PI)  delta_angle -= 2*M_PI;
        if (delta_angle < -M_PI) delta_angle += 2*M_PI;

        angle_accumulated_ += std::abs(delta_angle);
        last_capture_angle_ = cur_angle;

        if (angle_accumulated_ >= CAPTURE_INTERVAL_RAD) {
            angle_accumulated_ = 0.0;
            total_captures_++;

            auto trigger = std_msgs::msg::Bool();
            trigger.data = true;
            capture_pub_->publish(trigger);

            RCLCPP_INFO_THROTTLE(this->get_logger(), *this->get_clock(), 500,
                "[Round%d] 采集第%d张 | 角度=%.1f° r=%.2fm",
                circle_profile_idx_+1,
                total_captures_,
                cur_angle * 180.0 / M_PI,
                cur_r);
        }
    }

    // ── 主控制循环 ───────────────────────────────────────────────────────────
    void timer_callback() {
        int key = kb_reader_.read_key();

        // 圆周模式：只响应C（切换）、N（换参数）、空格（紧急停止）
        if (circle_mode_) {
            switch (key) {
                case 'c': case 'C':
                    circle_mode_ = false;
                    current_linear_ = 0.0;
                    current_angular_ = 0.0;
                    RCLCPP_INFO(this->get_logger(), "⏹ 退出圆周模式，切回手动");
                    break;
                case 'n': case 'N':
                    circle_profile_idx_ = (circle_profile_idx_ + 1) % N_CIRCLE_PROFILES;
                    total_captures_ = 0;
                    angle_accumulated_ = 0.0;
                    RCLCPP_INFO(this->get_logger(), "🔄 切换到 %s",
                        CIRCLE_PROFILES[circle_profile_idx_].name.c_str());
                    break;
                case ' ':
                    circle_mode_ = false;
                    current_linear_ = 0.0;
                    current_angular_ = 0.0;
                    {
                        auto stop = geometry_msgs::msg::Twist();
                        cmd_pub_->publish(stop);
                    }
                    RCLCPP_INFO(this->get_logger(), "🛑 紧急停止");
                    break;
                default:
                    break;
            }

            if (circle_mode_) {
                circle_control();
            }
            return;
        }

        // ── 手动模式（原版逻辑，新增C/N/T键）────────────────────────────────
        double lin = PROFILES[profile_idx_].linear;
        double ang = PROFILES[profile_idx_].angular;
        bool key_pressed = true;

        switch (key) {
            case 'w': case 'W':
                current_linear_  =  lin; current_angular_ =  0.0; break;
            case 's': case 'S':
                current_linear_  = -lin; current_angular_ =  0.0; break;
            case 'a': case 'A':
                current_linear_  =  0.0; current_angular_ =  ang; break;
            case 'd': case 'D':
                current_linear_  =  0.0; current_angular_ = -ang; break;
            case 'q': case 'Q':
                current_linear_  =  lin*0.7; current_angular_ =  ang*0.7; break;
            case 'e': case 'E':
                current_linear_  =  lin*0.7; current_angular_ = -ang*0.7; break;
            case ' ':
                current_linear_ = 0.0; current_angular_ = 0.0;
                RCLCPP_INFO(this->get_logger(), "⏹ 紧急停止"); break;
            case 'x': case 'X':
                current_linear_ = 0.0; current_angular_ = 0.0;
                running_ = false;
                RCLCPP_INFO(this->get_logger(), "👋 退出"); break;

            // ── 档位切换 ──────────────────────────────────────────────────
            case '1': profile_idx_ = 0;
                RCLCPP_INFO(this->get_logger(), "档位: %s", PROFILES[0].name.c_str()); break;
            case '2': profile_idx_ = 1;
                RCLCPP_INFO(this->get_logger(), "档位: %s", PROFILES[1].name.c_str()); break;
            case '3': profile_idx_ = 2;
                RCLCPP_INFO(this->get_logger(), "档位: %s", PROFILES[2].name.c_str()); break;

            // ── 新增：圆周模式切换 ────────────────────────────────────────
            case 'c': case 'C':
                circle_mode_ = true;
                last_capture_angle_ = std::atan2(robot_y_, robot_x_);
                angle_accumulated_ = 0.0;
                total_captures_ = 0;
                RCLCPP_INFO(this->get_logger(),
                    "🔄 启动圆周模式: %s | 先将车手动开到半径%.1fm处",
                    CIRCLE_PROFILES[circle_profile_idx_].name.c_str(),
                    CIRCLE_PROFILES[circle_profile_idx_].radius);
                return;

            // ── 新增：切换圆周参数组 ──────────────────────────────────────
            case 'n': case 'N':
                circle_profile_idx_ = (circle_profile_idx_ + 1) % N_CIRCLE_PROFILES;
                RCLCPP_INFO(this->get_logger(), "下一轮: %s",
                    CIRCLE_PROFILES[circle_profile_idx_].name.c_str()); break;

            // ── 新增：手动触发单帧采集 ────────────────────────────────────
            case 't': case 'T': {
                auto trigger = std_msgs::msg::Bool();
                trigger.data = true;
                capture_pub_->publish(trigger);
                total_captures_++;
                RCLCPP_INFO(this->get_logger(), "📷 手动触发采集 #%d", total_captures_);
                break;
            }

            default:
                key_pressed = false;
                current_linear_  *= 0.85;
                current_angular_ *= 0.85;
                if (std::abs(current_linear_)  < 0.01) current_linear_  = 0.0;
                if (std::abs(current_angular_) < 0.01) current_angular_ = 0.0;
                break;
        }

        auto msg = geometry_msgs::msg::Twist();
        msg.linear.x  = current_linear_;
        msg.angular.z = current_angular_;
        cmd_pub_->publish(msg);

        if (key_pressed && key != -1) {
            RCLCPP_INFO(this->get_logger(),
                "linear=%.2f angular=%.2f | 档位=%s",
                current_linear_, current_angular_,
                PROFILES[profile_idx_].name.c_str());
        }
    }

    void print_help() {
        std::cout << "\n========================================\n"
                  << "  Phase4 采集控制\n"
                  << "========================================\n"
                  << "  W/S/A/D/Q/E  手动驾驶\n"
                  << "  1/2/3        慢速/中速/快速档\n"
                  << "  空格         紧急停止\n"
                  << "  X            停止退出\n"
                  << "----------------------------------------\n"
                  << "  C  启动/停止 自动圆周模式\n"
                  << "     (启动前先手动开到目标半径)\n"
                  << "  N  切换圆周参数 Round1→2→3→4\n"
                  << "  T  手动触发单帧采集\n"
                  << "----------------------------------------\n"
                  << "  圆周模式下自动触发/capture_trigger\n"
                  << "  capture_node.py订阅并保存图片\n"
                  << "========================================\n\n";
    }

    // publishers / subscribers
    rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr capture_pub_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
    rclcpp::TimerBase::SharedPtr timer_;
    KeyboardReader kb_reader_;

    // 手动控制状态
    int    profile_idx_;
    double current_linear_;
    double current_angular_;
    bool   running_;

    // 圆周模式状态
    bool   circle_mode_;
    int    circle_profile_idx_;

    // odom状态
    bool   odom_ready_;
    double robot_x_, robot_y_, robot_yaw_;

    // 采集状态
    double last_capture_angle_;
    int    total_captures_;
    double angle_accumulated_;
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
