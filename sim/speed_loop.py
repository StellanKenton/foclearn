"""S5 步骤 ③：斜坡和速度环。三个空函数由学习者自己写，仿真外壳在 speed_sim.py。

约定：
    - 每 1 ms 调用一次 step()。
    - 转速都是机械转速，单位 rpm；电流单位 A。
    - PI 的参数是按 rad/s 算的：kp 的单位是 A/(rad/s)，ki 的单位是 A/rad。
    - iq 为正，转速增大。板上编码器方向相反，以后在固件里处理，这里不用管。
"""

from __future__ import annotations

import math

from current_pi import CurrentPi

TS = 1e-3                   # 速度环周期 (s)


class SpeedRamp:
    """斜坡：目标可以突然跳变，输出的命令只能一步一步走过去。"""

    def __init__(self, accel_rpm_s: float) -> None:
        self.accel_rpm_s = accel_rpm_s  # 加速度 (rpm/s)，大于 0；math.inf 表示不用斜坡
        self.value = 0.0                # 现在的命令 (rpm)

    def start(self, rpm: float) -> None:
        """让命令从 rpm 开始走。"""
        self.value = rpm

    def step(self, target_rpm: float) -> float:
        """走一步，返回新的命令 (rpm)，同时存进 self.value。

        要求：
            - 每次最多走 accel_rpm_s × TS，加速和减速、正转和反转都一样。
            - 最后正好停在目标上：不能走过头，也不能在目标两边来回跳。
            - 目标中途可以改变，从现在的命令接着走。
        """
        max_step = self.accel_rpm_s * TS
        delta = target_rpm - self.value
        if delta > max_step:
            self.value += max_step
        elif delta < -max_step:
            self.value -= max_step
        else:
            self.value = target_rpm
        return self.value


class SpeedController:
    """速度环：斜坡 → 转速误差 → PI → iq 命令。PI 直接用电流环写好的那个。"""

    def __init__(self, kp: float, ki: float, iq_max: float, accel_rpm_s: float,
                 anti_windup: bool = True, accel_ff: float = 0.0) -> None:
        self.iq_max = iq_max                            # iq 命令的上限 (A)
        self.accel_ff = accel_ff                        # 加速度前馈系数 J ÷ Kt，A/(rad/s²)，0 表示不用
        self.ramp = SpeedRamp(accel_rpm_s)
        self.pi = CurrentPi(kp, ki * TS, anti_windup)   # 用在这里，积分器的单位是 A

    def start(self, measured_rpm: float) -> None:
        """速度环启动时调用一次，之后才开始调用 step()。

        参数:
            measured_rpm: 启动这一刻测到的转速，电机可能已经在转

        要决定：斜坡从哪里开始，积分器从多少开始。
        """
        self.ramp.start(measured_rpm)
        self.pi.reset()

    def step(self, target_rpm: float, measured_rpm: float) -> float:
        """算一次。

        参数:
            target_rpm:   目标转速 (rpm)，可能突然跳变
            measured_rpm: 测到的转速 (rpm)

        返回:
            iq 命令 (A)，必须在 -iq_max 到 +iq_max 之间
        """
        previous_rpm = self.ramp.value
        ref_rpm = self.ramp.step(target_rpm)
        rpm_to_rad_s = math.tau / 60.0
        accel_rad_s2 = (ref_rpm - previous_rpm) / TS * rpm_to_rad_s
        iq_ff = accel_rad_s2 * self.accel_ff
        return self.pi.step(ref_rpm * rpm_to_rad_s, measured_rpm * rpm_to_rad_s,
                            self.iq_max, iq_ff)
