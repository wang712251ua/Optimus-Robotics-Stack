#!/usr/bin/env python3
"""
goal_manager.py
===============
职责：管理动态目标点，输出机器人视角的相对目标向量

设计原则：
  - 纯Python类，由StateBuilder实例化调用，不是独立ROS节点
  - 归一化系数固定50.0（覆盖大场景，保持物理比例）
  - xAI项目通过update()接口动态修改目标点，接口已预留

输出格式（3维，进入A类obs）：
  [distance/50.0, sin(angle), cos(angle)]
  distance: 机器人到目标的欧氏距离，除以50.0归一化
  angle:    目标相对机器人朝向的方位角（弧度）
"""

import math
import numpy as np


# 归一化系数（固定值，不允许运行时修改）
GOAL_NORM = 50.0   # 50米量程，保持物理比例


class GoalManager:
    """
    动态目标点管理器。

    Phase5默认目标：(5.0, 0.0)，固定不变
    xAI接口：调用update(x, y)动态切换目标
    """

    def __init__(self, initial_goal: tuple = (5.0, 0.0)):
        self._goal_x, self._goal_y = float(initial_goal[0]), float(initial_goal[1])
        self._goal_updated = False   # 本帧是否发生切换，StateBuilder读取后重置

    # ── xAI接口（Phase5可手动调用测试动态goal）────────────────────────────────
    def update(self, x: float, y: float):
        """
        更新目标点。
        Phase5：手动调用测试动态goal能力
        xAI项目：语言模型解析指令后调用此接口
        """
        self._goal_x = float(x)
        self._goal_y = float(y)
        self._goal_updated = True

    # ── 主要输出接口 ───────────────────────────────────────────────────────────
    def get_relative(self,
                     robot_x: float,
                     robot_y: float,
                     robot_heading: float) -> np.ndarray:
        """
        计算目标相对机器人的方向向量（3维）。

        参数：
          robot_x, robot_y: 机器人世界坐标（来自里程计）
          robot_heading:    机器人朝向角，弧度（来自里程计四元数转换）

        返回：
          np.ndarray [3]：[distance/50.0, sin(angle), cos(angle)]
          distance归一化到[0, ~1]，超过50米时>1（PPO可见，不截断）
          angle是相对机器人朝向的方位角
        """
        dx = self._goal_x - robot_x
        dy = self._goal_y - robot_y

        distance = math.sqrt(dx**2 + dy**2)
        # 目标在世界坐标的绝对角度，减去机器人朝向得到相对角度
        abs_angle      = math.atan2(dy, dx)
        relative_angle = abs_angle - robot_heading
        # 归一化到[-π, π]
        relative_angle = math.atan2(math.sin(relative_angle),
                                    math.cos(relative_angle))

        return np.array([
            distance / GOAL_NORM,
            math.sin(relative_angle),
            math.cos(relative_angle)
        ], dtype=np.float32)

    # ── StateBuilder辅助接口 ──────────────────────────────────────────────────
    def get_goal_world(self) -> tuple:
        """返回当前目标世界坐标，用于OptimusState.current_goal字段"""
        return (self._goal_x, self._goal_y)

    def pop_updated_flag(self) -> bool:
        """
        读取并重置goal_updated标志（脉冲信号）。
        StateBuilder每帧调用一次，用于填充OptimusState.goal_updated
        """
        flag = self._goal_updated
        self._goal_updated = False
        return flag

    def is_reached(self,
                   robot_x: float,
                   robot_y: float,
                   threshold: float = 1.0) -> bool:
        """
        判断是否到达目标（欧氏距离 < threshold）。
        threshold默认1.0米，PPO episode done条件之一
        """
        dx = self._goal_x - robot_x
        dy = self._goal_y - robot_y
        return math.sqrt(dx**2 + dy**2) < threshold
