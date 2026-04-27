#!/usr/bin/env python3
"""
interface_test.py
=================
Step 2 — 接口预留与测试

测试三个接口槽位：
  Test 1: xAI goal接口  → GoalManager.update() → goal_relative跳变
  Test 2: BCI接管接口   → bci_active_flag字段正确记录
  Test 3: GRPO接口      → action_trace.json的reflection_slot结构完整

运行方法：
  # 确保state_builder和trace_recorder都在运行
  python3 interface_test.py

输出：
  interface_test_report.json
"""

import rclpy
from rclpy.node import Node
from optimus_interfaces.msg import OptimusState
from std_msgs.msg import Float32MultiArray, Bool
import json
import time
import math
import sys
import os
import numpy as np

class InterfaceTestNode(Node):

    def __init__(self):
        super().__init__('interface_test')

        # 订阅optimus_state用于验证结果
        self._latest_state = None
        self.create_subscription(
            OptimusState, '/optimus_state', self._state_cb, 10)

        # xAI接口：发布新goal坐标到state_builder
        # state_builder订阅此topic更新GoalManager
        self._goal_pub = self.create_publisher(
            Float32MultiArray, '/interface/xai_goal', 10)

        # BCI接口：发布BCI接管信号到state_builder
        self._bci_pub = self.create_publisher(
            Float32MultiArray, '/interface/bci_signal', 10)

        self._results = {}
        self.get_logger().info('✅ InterfaceTestNode已启动')

    def _state_cb(self, msg: OptimusState):
        self._latest_state = msg

    def wait_for_state(self, timeout=5.0) -> bool:
        """等待state_builder发布数据"""
        t0 = time.time()
        while self._latest_state is None:
            rclpy.spin_once(self, timeout_sec=0.1)
            if time.time() - t0 > timeout:
                return False
        return True

    def spin_for(self, seconds: float):
        """spin指定秒数，等待state更新"""
        t0 = time.time()
        while time.time() - t0 < seconds:
            rclpy.spin_once(self, timeout_sec=0.05)

    # ══════════════════════════════════════════════════════════════════════════
    # Test 1: xAI Goal接口
    # ══════════════════════════════════════════════════════════════════════════

    def test_xai_goal(self) -> dict:
        """
        验证GoalManager能接收外部goal更新，并反映在goal_relative里。

        流程：
          1. 记录当前goal_relative
          2. 发布新goal坐标(20.0, 10.0)
          3. 等待state更新
          4. 验证goal_relative[0]（距离）发生跳变
          
          6. 恢复原始goal(5.0, 0.0)
        """
        print('\n── Test 1: xAI Goal接口 ──────────────────────────')

        # 记录初始状态
        self.spin_for(0.5)
        if self._latest_state is None:
            return {"status": "FAIL", "reason": "state_builder无响应"}

        init_dist = self._latest_state.goal_relative[0]
        print(f'  初始 goal_relative[0] = {init_dist:.4f} (距离/50)')

        # 发布新goal：(20.0, 10.0)，距离约22.4米
        new_goal = Float32MultiArray()
        new_goal.data = [20.0, 10.0]
        self._goal_pub.publish(new_goal)
        print(f'  发布新goal: (20.0, 10.0)，期望距离约22.4米')

        # 等待state更新（2帧，0.2秒）
        self.spin_for(0.3)

        new_dist  = self._latest_state.goal_relative[0]
        
        current_g = list(self._latest_state.current_goal)

        print(f'  更新后 goal_relative[0] = {new_dist:.4f}')
        
        print(f'  current_goal = {current_g}')

        # 验证距离跳变（新距离应约为22.4/50=0.448，与初始0.1差距明显）
        dist_changed = abs(new_dist - init_dist) > 0.1
        goal_correct = (abs(current_g[0] - 20.0) < 0.1 and
                        abs(current_g[1] - 10.0) < 0.1)

        # 恢复原始goal
        restore = Float32MultiArray()
        restore.data = [5.0, 0.0]
        self._goal_pub.publish(restore)
        self.spin_for(0.3)
        print(f'  已恢复goal到 (5.0, 0.0)')

        # 验证超过50米时goal_relative[0] > 1.0
        far_goal = Float32MultiArray()
        far_goal.data = [60.0, 0.0]
        self._goal_pub.publish(far_goal)
        self.spin_for(0.3)
        far_dist = self._latest_state.goal_relative[0]
        over_range_ok = far_dist > 1.0
        print(f'  超量程测试(60m): goal_relative[0]={far_dist:.3f} '
              f'{"✅>1.0" if over_range_ok else "❌应>1.0"}')

        # 恢复
        self._goal_pub.publish(restore)
        self.spin_for(0.3)

        status = "PASS" if (dist_changed and goal_correct and over_range_ok) else "FAIL"
        result = {
            "status":        status,
            "init_dist":     round(init_dist, 4),
            "new_dist":      round(new_dist, 4),
            "dist_changed":  dist_changed,
            "goal_correct":  goal_correct,
            "over_range_ok": over_range_ok,
            "note": "goal_updated是脉冲信号，不在此验证"
        }
        print(f'  结果: {status}')
        return result

    # ══════════════════════════════════════════════════════════════════════════
    # Test 2: BCI接管接口
    # ══════════════════════════════════════════════════════════════════════════

    def test_bci_interface(self) -> dict:
        """
        验证BCI信号能正确反映在optimus_state的C类字段里。

        注意：Phase5的BCI测试只验证字段记录，不验证实际控制权切换。
        控制权切换逻辑在Neuralink项目实现。

        流程：
          1. 发布BCI信号[0.3, -0.1]和active=True
          2. 验证state里bci_active_flag=True
          3. 验证bci_override_signal正确记录
          4. 关闭BCI，验证恢复False
        """
        print('\n── Test 2: BCI接管接口 ───────────────────────────')

        # 发布BCI信号：[active(1.0=True), linear_x, angular_z]
        bci_on = Float32MultiArray()
        bci_on.data = [1.0, 0.3, -0.1]   # active=True, 前进0.3, 左转0.1
        self._bci_pub.publish(bci_on)
        print(f'  发布BCI信号: active=True, [0.3, -0.1]')

        self.spin_for(0.3)

        bci_active = self._latest_state.bci_active_flag
        bci_signal = list(self._latest_state.bci_override_signal)
        print(f'  bci_active_flag = {bci_active}')
        print(f'  bci_override_signal = {bci_signal}')

        signal_ok = (abs(bci_signal[0] - 0.3) < 0.01 and
                     abs(bci_signal[1] - (-0.1)) < 0.01)

        # 关闭BCI
        bci_off = Float32MultiArray()
        bci_off.data = [0.0, 0.0, 0.0]
        self._bci_pub.publish(bci_off)
        self.spin_for(0.3)

        bci_after = self._latest_state.bci_active_flag
        print(f'  关闭后 bci_active_flag = {bci_after}')

        status = "PASS" if (bci_active and signal_ok and not bci_after) else "FAIL"
        result = {
            "status":      status,
            "bci_active":  bci_active,
            "signal_ok":   signal_ok,
            "restored":    not bci_after,
            "note":        "Phase5只验证字段记录，控制权切换在Neuralink项目实现"
        }
        print(f'  结果: {status}')
        return result

    # ══════════════════════════════════════════════════════════════════════════
    # Test 3: GRPO接口（action_trace.json结构验证）
    # ══════════════════════════════════════════════════════════════════════════

    def test_grpo_interface(self) -> dict:
        """
        验证action_trace.json的reflection_slot结构完整。
        这是离线测试，直接读文件，不需要发布消息。
        """
        print('\n── Test 3: GRPO接口（action_trace.json）─────────')

        trace_file = 'action_trace.json'
        if not os.path.exists(trace_file):
            print(f'  ❌ 找不到{trace_file}，请先运行trace_recorder_v2')
            return {"status": "SKIP", "reason": "文件不存在"}

        with open(trace_file, 'r') as f:
            data = json.load(f)

        traces = data.get('traces', [])
        if len(traces) == 0:
            return {"status": "FAIL", "reason": "traces为空"}

        # 检查第一帧和最后一帧
        errors = []
        for i, frame in enumerate([traces[0], traces[-1]]):
            label = "第一帧" if i == 0 else "最后帧"

            # reflection_slot结构检查
            rs = frame.get('reflection_slot', {})
            required = ['deepseek_score', 'failure_reason',
                        'reward_patch', 'reflection_status']
            for key in required:
                if key not in rs:
                    errors.append(f'{label}缺少reflection_slot.{key}')

            if rs.get('reflection_status') != 'pending':
                errors.append(f'{label} reflection_status应为pending')

            # observation字段检查
            obs = frame.get('observation', {})
            required_obs = ['gnn_features', 'depth_sectors', 'goal_relative',
                            'robot_state', 'tactile_active', 'vla_intent',
                            'obstacles_3d', 'velocity']
            for key in required_obs:
                if key not in obs:
                    errors.append(f'{label}缺少observation.{key}')

            # 维度检查
            if len(obs.get('gnn_features', [])) != 64:
                errors.append(f'{label} gnn_features维度错误')
            if len(obs.get('depth_sectors', [])) != 5:
                errors.append(f'{label} depth_sectors维度错误')
            if len(obs.get('goal_relative', [])) != 3:
                errors.append(f'{label} goal_relative维度错误')
            if len(obs.get('vla_intent', [])) != 9:
                errors.append(f'{label} vla_intent维度错误')

        total  = data.get('total_frames', 0)
        filtered = data.get('filtered_frames', 0)
        print(f'  总帧数: {total} | 过滤帧: {filtered}')
        print(f'  reflection_slot状态: {traces[0]["reflection_slot"]["reflection_status"]}')

        if errors:
            for e in errors:
                print(f'  ❌ {e}')
            status = "FAIL"
        else:
            print(f'  ✅ 所有字段结构正确')
            status = "PASS"

        result = {
            "status":         status,
            "total_frames":   total,
            "filtered_frames":filtered,
            "errors":         errors,
        }
        print(f'  结果: {status}')
        return result


def main():
    rclpy.init()
    node = InterfaceTestNode()

    print('=' * 52)
    print('  Step 2 接口测试')
    print('=' * 52)

    # 等待state_builder就绪
    print('\n等待state_builder...')
    if not node.wait_for_state(timeout=10.0):
        print('❌ state_builder无响应，请先启动')
        rclpy.shutdown()
        sys.exit(1)
    print('✅ state_builder已就绪\n')

    # 执行三项测试
    results = {}
    results['test1_xai_goal']      = node.test_xai_goal()
    results['test2_bci_interface'] = node.test_bci_interface()
    results['test3_grpo_trace']    = node.test_grpo_interface()

    # 汇总
    print('\n' + '=' * 52)
    print('  测试汇总')
    print('=' * 52)
    all_pass = True
    for name, r in results.items():
        status = r['status']
        icon   = '✅' if status == 'PASS' else ('⚠️' if status == 'SKIP' else '❌')
        print(f'  {icon} {name}: {status}')
        if status == 'FAIL':
            all_pass = False

    # 保存报告
    report = {
        "step":    "Step2_interface_test",
        "overall": "PASS" if all_pass else "FAIL",
        "results": results
    }
    def to_serializable(obj):
        if isinstance(obj, (np.float32, np.float64)): return float(obj)
        if isinstance(obj, (np.int32, np.int64)): return int(obj)
        raise TypeError(f'不可序列化: {type(obj)}')
    
    with open('interface_test_report.json', 'w') as f:
        json.dump(report, f, indent=2, default=to_serializable)  # ← 加default参数
    print(f'\n💾 报告已保存: interface_test_report.json')
    print('=' * 52)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
