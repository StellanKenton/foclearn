"""S4 步骤 ①：单轴电流环 PI 的仿真外壳。PI 本身在 current_pi.py，由学习者自己写。

对象：转子停在 0° 的 d 轴，就是一个 RL 电路，用 Pmsm 模型，参数取 S2 的实测值。
时序：和板子一致。t = k × 50 µs 采样并计算，25 µs 后新电压生效，再保持 50 µs。

三项检查：
    1. 0.3 A 阶跃：到 63 % 的时间、超调、稳态误差。
    2. 电机的 L、R 各偏 ±20 %，PI 参数不变：仍然稳定。
    3. 电压上限 0.6 V，给 0.3 A 再降到 0.1 A：比较有、没有抗饱和的恢复时间。

运行：.venv/bin/python sim/pi_step.py [--fc 1000]（判据按 500–2000 Hz 定）
输出：sim/out/pi_step.png
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Callable, List, Tuple

from chain import _configure_matplotlib_fonts
from current_pi import CurrentPi
from pmsm import Pmsm

OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "pi_step.png")

RS = 2.79               # 实测电阻 (Ω)
LS = 0.76e-3            # 实测电感 (H)

DT = 1e-6               # 电机模型步长 (s)
TS_STEPS = 50           # 控制周期 = 50 µs
DELAY_STEPS = 25        # 采样到新电压生效 = 25 µs
TS = TS_STEPS * DT

U_MAX = 6.9             # 检查 1、2 的电压上限 (V)，12 V ÷ √3，这两项不会饱和
STEP_A = 0.3            # 阶跃幅度 (A)

U_MAX_WINDUP = 0.6      # 检查 3 的电压上限 (V)，0.3 A 需要 0.84 V，一定会饱和
WINDUP_REF2 = 0.1       # 检查 3 降到的给定值 (A)
WINDUP_T1 = 5e-3        # 检查 3 降给定值的时刻 (s)
STABLE_OVERSHOOT = 20.0 # 检查 2 的超调上限 (%)，超过就当作快要振荡
RECOVER_BAND = 0.01     # 进入 ±10 mA 并且不再出去，算恢复

# 速查表的参考值，按"先算输出、再更新积分"仿真：带宽 (Hz) -> (到 63 % 的时间 µs, 超调 %)
SHEET = {500: (309.0, 0.0), 1000: (151.0, 1.0), 2000: (81.0, 12.0)}


@dataclass
class Trace:
    t: List[float] = field(default_factory=list)         # 每 1 µs 一点 (s)
    i: List[float] = field(default_factory=list)         # 真实电流 (A)
    u: List[float] = field(default_factory=list)         # 实际生效的电压 (V)
    integral: List[float] = field(default_factory=list)  # 积分器 (V)
    u_cmd_peak: float = 0.0                              # PI 输出的最大绝对值 (V)


def gains(fc: float) -> Tuple[float, float]:
    """零极点对消：Kp = L × ωc，Ki × Ts = R × ωc × Ts。"""
    wc = 2.0 * math.pi * fc
    return LS * wc, RS * wc * TS


def simulate(
    pi: CurrentPi,
    ref: Callable[[float], float],
    duration: float,
    u_max: float,
    rs: float = RS,
    ls: float = LS,
) -> Trace:
    """跑一段单轴电流环。iq 始终为 0，没有转矩，所以转子不动，也没有耦合项。"""
    motor = Pmsm(Pn=7, Rs=rs, Ld=ls, Lq=ls, psi_f=0.0035, J=3.7e-6)
    pi.reset()
    tr = Trace()
    u_new = 0.0
    u_now = 0.0

    for n in range(int(round(duration / DT))):
        t = n * DT
        phase = n % TS_STEPS
        if phase == 0:
            u_new = pi.step(ref(t), motor.id, u_max)
            tr.u_cmd_peak = max(tr.u_cmd_peak, abs(u_new))
        if phase == DELAY_STEPS:
            u_now = u_new
        tr.t.append(t)
        tr.i.append(motor.id)
        tr.u.append(u_now)
        tr.integral.append(pi.integral)
        motor.step(ud=u_now, uq=0.0, dt=DT)
    return tr


def step_metrics(tr: Trace, target: float) -> Tuple[float, float, float]:
    """返回 (到 63 % 的时间 µs, 超调 %, 稳态误差 mA)。没到 63 % 时时间是 nan。"""
    level = target * (1.0 - math.exp(-1.0))
    t63 = next((t for t, i in zip(tr.t, tr.i) if i >= level), math.nan)
    overshoot = max(0.0, max(tr.i) / target - 1.0)
    return t63 * 1e6, overshoot * 100.0, (tr.i[-1] - target) * 1e3


def recover_time(tr: Trace, t1: float, target: float, band: float) -> float:
    """t1 之后，电流最后一次离开 target ± band 的时刻距 t1 多久 (ms)。到结尾还没进去是 inf。"""
    if abs(tr.i[-1] - target) > band:
        return math.inf
    last = max((t for t, i in zip(tr.t, tr.i) if t >= t1 and abs(i - target) > band), default=t1)
    return (last - t1) * 1e3


def step_duration(fc: float) -> float:
    """阶跃仿真的时长 (s)：至少 5 ms，带宽低时取 10 个时间常数。"""
    return max(5e-3, 10.0 / (2.0 * math.pi * fc))


def _flag(ok: bool) -> str:
    return "OK" if ok else "FAIL"


def check_step(fc: float) -> Tuple[bool, Trace]:
    kp, ki_ts = gains(fc)
    tr = simulate(CurrentPi(kp, ki_ts), lambda t: STEP_A, step_duration(fc), U_MAX)
    t63, over, err = step_metrics(tr, STEP_A)
    print(f"[1] {STEP_A:g} A 阶跃，带宽 {fc:g} Hz，Kp = {kp:.2f} V/A，Ki·Ts = {ki_ts:.3f} V/A")
    print(f"    到 63 % {t63:.0f} µs，超调 {over:.1f} %，稳态误差 {err:+.2f} mA，"
          f"输出最大 {tr.u_cmd_peak:.2f} V")

    ok = abs(err) <= 1.0 and tr.u_cmd_peak <= U_MAX + 1e-9
    if fc in SHEET:
        t_ref, over_ref = SHEET[fc]
        near = abs(t63 / t_ref - 1.0) <= 0.1 and abs(over - over_ref) <= 2.0
        ok = ok and near
        print(f"    速查表：{t_ref:.0f} µs，约 {over_ref:.0f} %  {_flag(ok)}")
        if not near and t63 < t_ref:
            print("    比速查表快：先看是不是先更新积分、再算输出。那样也能用，但和表的算法不同，没法对比。")
    else:
        ok = ok and over < 10.0
        print(f"    速查表没有这个带宽，只检查稳态误差和超调 < 10 %  {_flag(ok)}")
    return ok, tr


def check_robust(fc: float) -> Tuple[bool, List[Tuple[str, Trace]]]:
    kp, ki_ts = gains(fc)
    print(f"[2] 电机参数偏差，PI 参数不变（要求超调 < {STABLE_OVERSHOOT:g} %，稳态误差 ≤ 1 mA）")
    ok = True
    traces = []
    for name, k_l, k_r in (("L −20 %", 0.8, 1.0), ("L +20 %", 1.2, 1.0),
                           ("R −20 %", 1.0, 0.8), ("R +20 %", 1.0, 1.2)):
        tr = simulate(CurrentPi(kp, ki_ts), lambda t: STEP_A, step_duration(fc), U_MAX,
                      rs=RS * k_r, ls=LS * k_l)
        t63, over, err = step_metrics(tr, STEP_A)
        good = over < STABLE_OVERSHOOT and abs(err) <= 1.0
        ok = ok and good
        traces.append((name, tr))
        print(f"    {name}：到 63 % {t63:.0f} µs，超调 {over:.1f} %，"
              f"稳态误差 {err:+.2f} mA  {_flag(good)}")
    return ok, traces


def check_windup(fc: float) -> Tuple[bool, Trace, Trace]:
    kp, ki_ts = gains(fc)

    def ref(t: float) -> float:
        return STEP_A if t < WINDUP_T1 else WINDUP_REF2

    tr_on = simulate(CurrentPi(kp, ki_ts, True), ref, 20e-3, U_MAX_WINDUP)
    tr_off = simulate(CurrentPi(kp, ki_ts, False), ref, 20e-3, U_MAX_WINDUP)
    t_on = recover_time(tr_on, WINDUP_T1, WINDUP_REF2, RECOVER_BAND)
    t_off = recover_time(tr_off, WINDUP_T1, WINDUP_REF2, RECOVER_BAND)
    limited = max(tr_on.u_cmd_peak, tr_off.u_cmd_peak) <= U_MAX_WINDUP + 1e-9
    ok = limited and t_on < 1.0 and t_off > 3.0 * t_on

    print(f"[3] 抗饱和：电压上限 {U_MAX_WINDUP:g} V，{STEP_A:g} A 保持 {WINDUP_T1 * 1e3:g} ms "
          f"后降到 {WINDUP_REF2:g} A")
    for name, tr, t_rec in (("有抗饱和", tr_on, t_on), ("没有　　", tr_off, t_off)):
        print(f"    {name}：积分器最大 {max(tr.integral):.2f} V，恢复用 {t_rec:.2f} ms")
    print(f"    要求：输出不超过上限，有抗饱和时 < 1 ms，没有时慢 3 倍以上  {_flag(ok)}")
    if not limited:
        print("    输出超过了上限：anti_windup = False 时也要限幅。")
    return ok, tr_on, tr_off


def plot(fc: float, nominal: Trace, robust: List[Tuple[str, Trace]],
         tr_on: Trace, tr_off: Trace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax_step, ax_robust, ax_wi, ax_wu = axes.flat
    n_zoom = int(1.5e-3 / DT)

    def ms(tr: Trace) -> List[float]:
        return [t * 1e3 for t in tr.t]

    ax_step.plot(ms(nominal)[:n_zoom], nominal.i[:n_zoom], lw=2.0, label="电流")
    ax_step.axhline(STEP_A, color="gray", ls="--", lw=0.8, label="给定值")
    ax_step.axhline(STEP_A * (1.0 - math.exp(-1.0)), color="gray", ls=":", lw=0.8, label="63 %")
    ax_step.set_title(f"1. {STEP_A:g} A 阶跃，带宽 {fc:g} Hz")

    for name, tr in robust:
        ax_robust.plot(ms(tr)[:n_zoom], tr.i[:n_zoom], lw=1.3, label=name)
    ax_robust.axhline(STEP_A, color="gray", ls="--", lw=0.8)
    ax_robust.set_title("2. 电机参数偏差 ±20 %")

    for name, tr, color in (("有抗饱和", tr_on, "#1f77b4"), ("没有抗饱和", tr_off, "#d62728")):
        ax_wi.plot(ms(tr), tr.i, lw=1.5, color=color, label=name)
        ax_wu.plot(ms(tr), tr.integral, lw=1.5, color=color, label=name)
    ax_wi.step([0.0, WINDUP_T1 * 1e3, 20.0], [STEP_A, WINDUP_REF2, WINDUP_REF2],
               where="post", color="gray", ls="--", lw=0.8, label="给定值")
    ax_wi.set_title(f"3. 上限 {U_MAX_WINDUP:g} V 时的电流")
    ax_wu.axhline(U_MAX_WINDUP, color="gray", ls="--", lw=0.8, label="电压上限")
    ax_wu.set_title("3. 同一过程的积分器")

    for ax in axes.flat:
        ax.set_xlabel("时间 (ms)")
        ax.set_ylabel("电流 (A)")
        ax.grid(True, ls="--", alpha=0.4)
        ax.legend()
    ax_wu.set_ylabel("积分器 (V)")

    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=150)
    plt.close(fig)
    print(f"曲线已保存：{OUT_PATH}")


def main() -> int:
    parser = argparse.ArgumentParser(description="单轴电流环 PI 仿真")
    parser.add_argument("--fc", type=float, default=1000.0, help="电流环带宽 (Hz)，默认 1000")
    args = parser.parse_args()
    if args.fc <= 0.0:
        parser.error("--fc 必须大于 0")

    try:
        ok1, nominal = check_step(args.fc)
        ok2, robust = check_robust(args.fc)
        ok3, tr_on, tr_off = check_windup(args.fc)
    except NotImplementedError as exc:
        print(exc)
        return 1
    plot(args.fc, nominal, robust, tr_on, tr_off)
    print("全部通过" if ok1 and ok2 and ok3 else "有检查没通过")
    return 0 if ok1 and ok2 and ok3 else 1


if __name__ == "__main__":
    sys.exit(main())
