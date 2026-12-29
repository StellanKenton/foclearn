"""用真实数据比较几种测速方法：晚多少、抖多少。算法在 speed_est.py。

    /config/Desktop/code/foclearn/.venv/bin/python speed_compare.py

数据在 data/s5/（2026-12-29，M1）。每行一次读角度：
    t_ms 读角度的时刻，raw 原始角度，t_iq_ms 和 iq_mA 是 iq 平均值的中间时刻和大小。
iq 为正时 raw 变小（编码器方向和电角度相反），所以 acc_p100 的转速是负的。

"晚多少"：加速段用一条光滑曲线拟合整段角度，它的斜率当作真实转速，
          (真实 - 测到) ÷ 加速度 = 晚的时间。
"抖多少"：匀速段里 35 Hz 以上的波动的标准差。更慢的波动不算：转子被固定电流
          拉着转，真的会以约 23.5 Hz 晃；磁铁没对正，另有 14 Hz 和 29 Hz 的波动。
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from speed_est import COUNTS_PER_REV, MMethod, SpeedPll

HERE = pathlib.Path(__file__).parent
DATA = HERE / "data" / "s5"
PNG = HERE / "out" / "speed_compare.png"
RPM_PER_COUNT_MS = 60e3 / COUNTS_PER_REV    # 1 格/ms 是多少 rpm
ACC_RUNS = ("acc_p100", "acc_n100", "acc_p50", "acc_n50")
STEADY = {"if_p50": (11895.0, 14895.0), "if_n50": (12011.0, 15011.0)}  # 匀速段 (ms)
SETTLE_MS = 45.0                            # 加速开始后，等各种方法进入稳定的滞后
JITTER_FROM_HZ = 35.0

METHODS = (
    ("M 16 ms", lambda: MMethod(16)),
    ("M 8 ms", lambda: MMethod(8)),
    ("M 4 ms", lambda: MMethod(4)),
    ("PLL 50 Hz, 0.7", lambda: SpeedPll(50.0, 0.7)),
    ("PLL 80 Hz, 1.0", lambda: SpeedPll(80.0, 1.0)),
)


def load(name: str):
    d = np.loadtxt(DATA / f"{name}.csv", delimiter=",", skiprows=1)
    return d[:, 0], d[:, 1].astype(int), d[:, 3]


def estimate(make, t: np.ndarray, raw: np.ndarray) -> np.ndarray:
    est = make()
    return np.array([est.step(float(a), int(b)) for a, b in zip(t, raw)])


def acceleration_part(name: str):
    """返回 时刻、原始角度、真实转速、加速度 (rpm/ms)、用来比较的部分。"""
    t, raw, iq = load(name)
    on = np.where(np.abs(iq) > 0.6 * np.abs(iq).max())[0]
    part = (t > t[on[0]] + 5.0) & (t < t[on[-1]] - 2.0)
    x = np.unwrap(raw, period=COUNTS_PER_REV).astype(float)
    mid = t[part].mean()
    fit = np.polyfit(t[part] - mid, x[part], 3)
    speed = np.polyval(np.polyder(fit), t - mid) * RPM_PER_COUNT_MS
    acc = np.polyval(np.polyder(fit, 2), t - mid) * RPM_PER_COUNT_MS
    return t, raw, speed, acc, part & (t > t[on[0]] + SETTLE_MS)


def lag_ms(make) -> float:
    lags = []
    for name in ACC_RUNS:
        t, raw, speed, acc, use = acceleration_part(name)
        error = speed - estimate(make, t, raw)
        lags.append(error[use].mean() / acc[use].mean())
    return float(np.mean(lags))


def jitter_rpm(make) -> float:
    out = []
    for name, (start, end) in STEADY.items():
        t, raw, _ = load(name)
        use = (t > start) & (t < end)
        v = estimate(make, t, raw)[use]
        window = np.hanning(len(v))
        power = np.abs(np.fft.rfft((v - v.mean()) * window)) ** 2
        freq = np.fft.rfftfreq(len(v), 1e-3 * np.mean(np.diff(t[use])))
        out.append(2.0 * power[freq > JITTER_FROM_HZ].sum() / (len(v) * np.sum(window ** 2)))
    return float(np.sqrt(np.mean(out)))


def plot(done) -> None:
    fig, (top, low) = plt.subplots(2, 1, figsize=(9, 8))
    t, raw, speed, _, use = acceleration_part("acc_n50")
    top.plot(t[use], speed[use], "k", lw=2.5, alpha=0.4, label="reference")
    for name, make in done:
        top.plot(t[use], estimate(make, t, raw)[use], lw=1, label=name)
    top.set(title="acc_n50: later = lower", xlabel="t (ms)", ylabel="rpm")
    t, raw, _ = load("if_n50")
    start = STEADY["if_n50"][0]
    use = (t > start) & (t < start + 300.0)
    for name, make in done:
        low.plot(t[use], estimate(make, t, raw)[use], lw=1, label=name)
    low.set(title="if_n50: constant 428.6 rpm", xlabel="t (ms)", ylabel="rpm")
    for ax in (top, low):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    PNG.parent.mkdir(exist_ok=True)
    fig.savefig(PNG, dpi=130)


def main() -> None:
    done = []
    print(f"{'方法':<16}{'晚多少 (ms)':>12}{'抖多少 (rpm)':>14}")
    for name, make in METHODS:
        try:
            print(f"{name:<18}{lag_ms(make):>10.2f}{jitter_rpm(make):>14.2f}")
            done.append((name, make))
        except NotImplementedError as e:
            print(f"{name:<18}{e}")
    if done:
        plot(done)
        print(f"图：{PNG}")


if __name__ == "__main__":
    main()
