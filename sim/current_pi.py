"""电流环单轴 PI。step() 由学习者自己写，仿真外壳在 pi_step.py。

约定：
    - d、q 轴各用一个实例，这里只管一个轴，不含前馈。
    - 每 50 µs 调用一次 step()。
    - integral 是积分器，单位 V。pi_step.py 会读它来画图，名字不要改。
"""

from __future__ import annotations


class CurrentPi:
    """单轴电流 PI，带输出限幅和抗饱和。"""

    def __init__(self, kp: float, ki_ts: float, anti_windup: bool = True) -> None:
        self.kp = kp                    # 比例系数 (V/A)
        self.ki_ts = ki_ts              # 每拍积分系数 Ki × Ts (V/A)
        self.anti_windup = anti_windup  # False 时只限幅、不做抗饱和，用来对比
        self.integral = 0.0             # 积分器 (V)

    def reset(self) -> None:
        self.integral = 0.0

    def step(self, ref: float, meas: float, u_max: float, feed_forward: float = 0.0) -> float:
        """算一拍。

        参数:
            ref:          电流给定值 (A)
            meas:         电流测量值 (A)
            u_max:        电压上限 (V)，大于等于 0，每拍可以不同
            feed_forward: 前馈电压 (V)，加在限幅之前，默认 0.0

        返回:
            输出电压 (V)，必须在 -u_max 到 +u_max 之间
        """
        error = ref - meas
        voltage = self.kp * error + self.integral + feed_forward
        output = max(-u_max, min(voltage, u_max))

        delta = self.ki_ts * error
        if not self.anti_windup or (voltage - output) * delta <= 0:
            self.integral += delta

        return output
