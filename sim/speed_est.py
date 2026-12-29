"""测速算法。两个 step() 由学习者自己写，对比外壳在 speed_compare.py。

约定：
    - 每读到一个新角度调用一次 step()，间隔约 1 ms，但不完全相等，所以要用时间戳。
    - 只能用这一次和以前的数据，不能用以后的数据（单片机里也没有）。
    - 返回机械转速 (rpm)，raw 变大时为正。
"""

from __future__ import annotations

COUNTS_PER_REV = 4096


class MMethod:
    """M 法：窗口里走过的格数 ÷ 窗口的时间。"""

    def __init__(self, window: int) -> None:
        self.window = window            # 窗口有几个间隔，1 个间隔约 1 ms

    def step(self, t_ms: float, raw: int) -> float:
        """算一次。

        参数:
            t_ms: 读这个角度的时刻 (ms)
            raw:  AS5600 原始角度，0 到 4095，会从 4095 跳回 0

        返回:
            转速 (rpm)。窗口还没满时，用已有的数据算；只有 1 个数据时返回 0。
        """
        if not hasattr(self, "_points"):
            from collections import deque

            self._points = deque(maxlen=self.window + 1)
            self._points.append((t_ms, raw))
            return 0.0

        # Unwrap each step before measuring displacement across the window.
        last_position = self._points[-1][1]
        half = COUNTS_PER_REV // 2
        delta = (raw - last_position + half) % COUNTS_PER_REV - half
        position = last_position + delta
        self._points.append((t_ms, position))

        start_ms, start_position = self._points[0]
        elapsed_ms = t_ms - start_ms
        if elapsed_ms <= 0:
            return 0.0
        return (position - start_position) * 60_000 / (COUNTS_PER_REV * elapsed_ms)


class SpeedPll:
    """PLL：内部有一个估计角度，用 PI 让它追上测到的角度，积分器就是转速。"""

    def __init__(self, bandwidth_hz: float, zeta: float) -> None:
        self.bandwidth_hz = bandwidth_hz    # 自然频率 (Hz)
        self.zeta = zeta                    # 阻尼比

    def step(self, t_ms: float, raw: int) -> float:
        """算一次，参数和返回值同 MMethod.step()。"""
        raise NotImplementedError("SpeedPll.step() 还没写")
