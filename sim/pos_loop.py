"""S5 步骤 ⑦：梯形规划和位置环。四个空函数由学习者自己写，仿真外壳在 pos_sim.py。

约定：
    - 每 1 ms 调用一次 step()，和速度环在同一个时刻，先算位置环，再算速度环。
    - 角度是机械角，单位度，可以超过 360，也可以是负数（多圈累加，不回绕）。
    - 转速单位 rpm。1 rpm = 6 °/s。
    - 角度增大的方向就是转速为正的方向。
"""

from __future__ import annotations

import math
from typing import Tuple

from speed_loop import TS, SpeedController

DEG_S_PER_RPM = 6.0         # 1 rpm 是多少 °/s


class TrapezoidPlanner:
    """梯形规划：目标角度可以突然跳变，规划出来的角度和转速是连续的一条路。"""

    def __init__(self, v_max_rpm: float, accel_rpm_s: float) -> None:
        self.v_max_rpm = v_max_rpm      # 最高转速 (rpm)，大于 0
        self.accel_rpm_s = accel_rpm_s  # 加速度，减速也用它 (rpm/s)，大于 0
        self.position = 0.0             # 规划到的角度 (度)
        self.velocity = 0.0             # 规划到的转速 (rpm)，有正负

    def start(self, position_deg: float, velocity_rpm: float) -> None:
        """从这个角度和这个转速开始规划。"""
        self.position = position_deg
        self.velocity = velocity_rpm

    def step(self, target_deg: float) -> Tuple[float, float]:
        """走一步，更新 self.position 和 self.velocity，并返回这两个值。

        要求：
            - 转速不超过 v_max_rpm，每步最多变 accel_rpm_s × TS，正转和反转都一样。
            - 最后正好停在目标上：角度等于目标，转速等于 0，以后不再动。
            - 路程太短时到不了 v_max_rpm，自动变成三角形，不用单独写一种情况。
            - 目标中途可以改变，从现在的角度和转速接着走，转速不能跳。

        每一步只要想一个问题：离目标还有这么远，现在最快能多快，才来得及停下？
        """
        distance = target_deg - self.position
        dv = self.accel_rpm_s * TS
        deg_per_rpm = DEG_S_PER_RPM * TS

        # Include this step in the stopping distance. At n full speed steps,
        # braking covers n + (n - 1) + ... + 1 units of dv * deg_per_rpm.
        units = abs(distance) / (dv * deg_per_rpm)
        n = math.floor(math.sqrt(2.0 * units + 0.25) - 0.5)
        brake_rpm = dv * (n / 2.0 + units / (n + 1))
        desired = math.copysign(min(brake_rpm, self.v_max_rpm), distance)

        change = desired - self.velocity
        if abs(change) <= dv:
            self.velocity = desired
        else:
            self.velocity += math.copysign(dv, change)

        # Snap only when the last move fits both the speed and braking limits.
        final_step = min(dv, self.v_max_rpm) * deg_per_rpm
        if abs(distance) <= final_step and self.velocity == desired:
            self.position = target_deg
        else:
            self.position += self.velocity * deg_per_rpm
        return self.position, self.velocity


class PositionController:
    """位置环：规划 → 角度误差 × Kpos + 规划的转速 → 速度环 → iq 命令。"""

    def __init__(self, k_pos: float, planner: TrapezoidPlanner, speed: SpeedController,
                 max_command_rpm: float) -> None:
        self.k_pos = k_pos              # 位置环比例系数 (1/s)
        self.max_command_rpm = max_command_rpm  # 速度命令的上限 (rpm)，正转和反转都一样，比规划的最高转速大
        self.planner = planner
        self.speed = speed              # 步骤 ③ 写好的速度环，里面的斜坡比规划快得多，不会挡路

    def start(self, measured_deg: float, measured_rpm: float) -> None:
        """位置环启动时调用一次，之后才开始调用 step()。电机可能已经在转。"""
        self.planner.start(measured_deg, measured_rpm)
        self.speed.start(measured_rpm)

    def step(self, target_deg: float, measured_deg: float, measured_rpm: float) -> float:
        """算一次。

        参数:
            target_deg:   目标角度 (度)，可能突然跳变
            measured_deg: 测到的角度 (度)，已经多圈累加
            measured_rpm: 测到的转速 (rpm)

        返回:
            iq 命令 (A)，由速度环给出

        注意单位：角度误差是度，k_pos 是 1/s，速度环要的是 rpm。
        给速度环的命令不能超过 ±max_command_rpm：转子被按住时误差会一直变大。
        """
        position, velocity = self.planner.step(target_deg)
        correction_rpm = self.k_pos * (position - measured_deg) / DEG_S_PER_RPM
        command_rpm = velocity + correction_rpm
        command_rpm = max(-self.max_command_rpm, min(command_rpm, self.max_command_rpm))
        return self.speed.step(command_rpm, measured_rpm)
