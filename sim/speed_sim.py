"""S5 步骤 ③：速度环的仿真外壳。斜坡和速度环在 speed_loop.py，由学习者自己写。

    /config/Desktop/code/foclearn/.venv/bin/python speed_sim.py [--fc 10|20] [--accel 5000]

时序和板子一致：
    - 角度每 1 ms 读一次，读到的是 0.286 ms 以前的位置（AS5600 的滤波），再过 0.15 ms 才用上。
    - 测速用 speed_est.py 的 MMethod，窗口 4 ms。
    - 电流环 20 kHz、500 Hz 带宽，用 current_pi.py 的 CurrentPi，加上反电动势前馈，上限 2.5 V。

传感器的误差是从 2026-12-29 的 12 段加速和滑行数据拟合的：每圈 1 次、2 次、4 次的波动，加上噪声。
没有加齿槽转矩：还没测过，放到步骤 ⑥。

六项检查：
    1. 斜坡单独检查，不接电机。
    2. 0 → 500 rpm，不用斜坡，iq 上限 100 mA：有、没有抗饱和。
    3. 300 → 350 rpm 小阶跃：测速窗口 4 ms 和 16 ms。
    4. 电机的 J 偏 ±30 %，PI 参数不变。
    5. 0 → 500 rpm，用斜坡：有、没有加速度前馈。
    6. 电机已经在 300 rpm 转着，这时才启动速度环，积分器里还留着上次的值。
输出：out/speed_sim.png
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
from typing import Callable, List, Tuple

import numpy as np

from chain import _configure_matplotlib_fonts
from current_pi import CurrentPi
from pmsm import Pmsm
from speed_est import COUNTS_PER_REV, MMethod
from speed_loop import SpeedController, SpeedRamp

PNG = pathlib.Path(__file__).parent / "out" / "speed_sim.png"

# M1，S2、S4、S5 的实测值
POLE_PAIRS, RS, LS, PSI = 7, 2.79, 0.76e-3, 3.45e-3
KT = 1.5 * POLE_PAIRS * PSI             # 0.0362 N·m/A
J = 3.389e-6                            # kg·m²
FRICTION = 0.0282 * KT                  # 摩擦转矩 (N·m)，约等于 28 mA
GAINS = {10: (0.005882, 0.07392), 20: (0.011765, 0.29568)}  # 步骤 ② 手算的 Kp、Ki
IQ_MAX = 0.1                            # A
ACCEL_FF = J / KT                       # 加速度前馈系数，A/(rad/s²)
RPM = 60.0 / (2.0 * math.pi)            # 1 rad/s 是多少 rpm

DT = 12.5e-6                            # 电机模型步长 (s)
SUBSTEPS = 4                            # 电流环周期 50 µs
DELAY_SUBSTEPS = 2                      # 新电压晚 25 µs 生效
TS_I = SUBSTEPS * DT
READ_EVERY, USE_AFTER = 20, 3           # 每 20 拍读一次角度，再过 3 拍用上
FILTER_BEATS = 0.286e-3 / TS_I          # AS5600 滤波的滞后，换成拍数
U_MAX = 2.5                             # 电压上限 (V)
FC_I = 500.0                            # 电流环带宽 (Hz)

SENSOR = ((1, 3.01, -0.33), (2, 2.18, 0.37), (4, -0.49, 2.02))  # 每圈几次，cos 和 sin 的格数
SENSOR_NOISE = 1.2                      # 格，标准差
PRE_ROLL_S = 0.03                       # 启动前先转一会儿，把测速窗口填满
SEEDS = 6                               # 小阶跃重复几次取平均，去掉噪声


class Trace:
    """每 50 µs 一点。t = 0 时启动速度环。"""

    def __init__(self, n: int) -> None:
        self.t = (np.arange(n) * TS_I) - PRE_ROLL_S
        self.rpm = np.zeros(n)          # 真实转速
        self.iq = np.zeros(n)           # 真实电流 (A)
        self.command = np.full(n, np.nan)   # 斜坡给出的命令 (rpm)，启动前没有
        self.iq_ref_peak = 0.0          # iq 命令的最大绝对值 (A)

    def part(self, start: float, end: float) -> np.ndarray:
        return (self.t >= start) & (self.t < end)


def read_angle(theta: float, rng: np.random.Generator, noise: float = SENSOR_NOISE) -> int:
    """真实的机械角 (rad) -> AS5600 的读数。"""
    error = sum(c * math.cos(n * theta) + s * math.sin(n * theta) for n, c, s in SENSOR)
    counts = theta / (2.0 * math.pi) * COUNTS_PER_REV + error + rng.normal(0.0, noise)
    return int(math.floor(counts + 0.5)) % COUNTS_PER_REV


def simulate(target: Callable[[float], float], duration: float, fc: int, accel: float = math.inf,
             window: int = 4, j_scale: float = 1.0, rpm0: float = 0.0, anti_windup: bool = True,
             leftover: float = 0.0, accel_ff: float = 0.0, seed: int = 0,
             controller=SpeedController) -> Trace:
    """leftover: 启动前积分器里已有的值 (A)，模仿上一次运行留下的。controller: 换成 cfoc.SpeedController 就是 C 版。"""
    rng = np.random.default_rng(seed)
    motor = Pmsm(Pn=POLE_PAIRS, Rs=RS, Ld=LS, Lq=LS, psi_f=PSI, J=J * j_scale)
    motor.reset(omega_m=rpm0 / RPM)
    kp, ki = GAINS[fc]
    loop = controller(kp, ki, IQ_MAX, accel, anti_windup, accel_ff)
    wc = 2.0 * math.pi * FC_I
    pi_d, pi_q = (CurrentPi(LS * wc, RS * wc * TS_I) for _ in range(2))
    meter = MMethod(window)

    n = int(round((duration + PRE_ROLL_S) / TS_I))
    tr = Trace(n)
    theta = float(rng.uniform(0.0, 2.0 * math.pi))      # 每次从不同的角度开始
    past = [theta - motor.omega_m * TS_I * k for k in range(8)]     # past[0] 是现在
    sample, use_at, started = 0, -1, False
    rpm, iq_ref = rpm0, 0.0
    ud = 0.0
    uq = ud_new = uq_new = motor.omega_e * PSI

    for k in range(n):
        if k % READ_EVERY == 0:
            whole = int(FILTER_BEATS)
            frac = FILTER_BEATS - whole
            sample = read_angle(past[whole] * (1.0 - frac) + past[whole + 1] * frac, rng)
            use_at, read_ms = k + USE_AFTER, k * TS_I * 1e3
        if k == use_at:
            rpm = meter.step(read_ms, sample)
            if tr.t[k] >= 0.0:
                if not started:
                    loop.pi.integral = leftover
                    loop.start(rpm)
                    started = True
                iq_ref = loop.step(target(float(tr.t[k])), rpm)
                tr.iq_ref_peak = max(tr.iq_ref_peak, abs(iq_ref))

        omega_e = rpm / RPM * POLE_PAIRS
        ud_new = pi_d.step(0.0, motor.id, U_MAX, -omega_e * LS * iq_ref)
        uq_new = pi_q.step(iq_ref, motor.iq, U_MAX, omega_e * PSI)
        for sub in range(SUBSTEPS):
            if sub == DELAY_SUBSTEPS:
                ud, uq = ud_new, uq_new
            before, torque = motor.omega_m, motor.te
            if before == 0.0 and abs(torque) <= FRICTION:
                load = torque                           # 推不动，停着
            else:
                load = math.copysign(FRICTION, before if before != 0.0 else torque)
            motor.step(ud, uq, DT, load)
            if before * motor.omega_m < 0.0:
                motor.omega_m = 0.0                     # 摩擦只能让它停，不能让它倒转
            if not started:
                motor.omega_m = rpm0 / RPM              # 启动前转速保持不变
            theta += motor.omega_m * DT
        past.insert(0, theta)
        past.pop()
        tr.rpm[k], tr.iq[k] = motor.omega_m * RPM, motor.iq
        if started:
            tr.command[k] = loop.ramp.value
    return tr


def average(**kw) -> Trace:
    """换几个起始角度和噪声，取平均曲线。"""
    runs = [simulate(seed=s, **kw) for s in range(SEEDS)]
    out = runs[0]
    out.rpm = np.mean([r.rpm for r in runs], axis=0)
    out.iq = np.mean([r.iq for r in runs], axis=0)
    out.iq_ref_peak = max(r.iq_ref_peak for r in runs)
    return out


def _flag(ok: bool) -> str:
    return "OK" if ok else "FAIL"


def _within_limit(*traces: Trace) -> bool:
    if all(tr.iq_ref_peak <= IQ_MAX + 1e-9 for tr in traces):
        return True
    print("    iq 命令超过了上限")
    return False


def check_ramp() -> bool:
    def walk(start: float, target: float, steps: int, accel: float = 5000.0) -> List[float]:
        ramp = SpeedRamp(accel)
        ramp.start(start)
        return [ramp.step(target) for _ in range(steps)]

    print("[1] 斜坡，5000 rpm/s，每步 5 rpm")
    cases = []
    up = walk(0.0, 500.0, 120)
    cases.append(("0 → 500：第 1 步 5，第 100 步 500，然后不动",
                  math.isclose(up[0], 5.0) and math.isclose(up[98], 495.0)
                  and all(abs(v - 500.0) < 1e-6 for v in up[99:])))
    down = walk(500.0, -200.0, 150)
    cases.append(("500 → −200：第 140 步到，然后不动",
                  math.isclose(down[0], 495.0) and math.isclose(down[138], -195.0)
                  and all(abs(v + 200.0) < 1e-6 for v in down[139:])))
    odd = walk(0.0, 502.0, 120)
    cases.append(("0 → 502：目标不是 5 的倍数，也正好停在 502",
                  max(odd) <= 502.0 + 1e-6 and all(abs(v - 502.0) < 1e-6 for v in odd[100:])))
    ramp = SpeedRamp(5000.0)
    ramp.start(0.0)
    for _ in range(50):
        ramp.step(500.0)
    cases.append(("走到 250 时目标改成 100：下一步 245", math.isclose(ramp.step(100.0), 245.0)))
    cases.append(("返回值也存在 self.value 里", math.isclose(ramp.value, 245.0)))
    cases.append(("加速度 = math.inf：一步到位", walk(0.0, -500.0, 1, math.inf) == [-500.0]))
    for name, good in cases:
        print(f"    {name}  {_flag(good)}")
    return all(good for _, good in cases)


def check_windup(fc: int) -> Tuple[bool, Trace, Trace]:
    on, off = (simulate(lambda t: 500.0, 0.6, fc, anti_windup=a) for a in (True, False))
    over_on, over_off = (tr.rpm.max() / 5.0 - 100.0 for tr in (on, off))
    ok = _within_limit(on, off) and over_on < 5.0 and over_off > 20.0
    print("[2] 0 → 500 rpm，不用斜坡，iq 上限 100 mA")
    print(f"    有抗饱和：最高 {on.rpm.max():.0f} rpm，超调 {over_on:.1f} %")
    print(f"    没有　　：最高 {off.rpm.max():.0f} rpm，超调 {over_off:.1f} %")
    print(f"    要求：有抗饱和时 < 5 %，没有时明显冲过头  {_flag(ok)}")
    return ok, on, off


STEP_AT = 0.3


def small_step(fc: int, **kw) -> Tuple[Trace, float, float]:
    """300 → 350 rpm。返回平均曲线、超调 (%)、最后 0.1 s 还剩多少摆动 (rpm)。"""
    tr = average(target=lambda t: 300.0 if t < STEP_AT else 350.0, duration=0.8, fc=fc, rpm0=300.0, **kw)
    over = (tr.rpm[tr.part(STEP_AT, 0.8)].max() - 350.0) / 50.0 * 100.0
    return tr, over, float(np.ptp(tr.rpm[tr.part(0.7, 0.8)]) / 2.0)


def check_window(fc: int) -> Tuple[bool, Trace, Trace]:
    print(f"[3] 300 → 350 rpm 小阶跃，{SEEDS} 次平均")
    fast, over_fast, _ = small_step(fc, window=4)
    slow, over_slow, _ = small_step(fc, window=16)
    ok = _within_limit(fast, slow) and over_fast < 45.0 and over_slow > over_fast + 10.0
    print(f"    测速窗口  4 ms：超调 {over_fast:.0f} %")
    print(f"    测速窗口 16 ms：超调 {over_slow:.0f} %")
    print(f"    要求：4 ms 时 < 45 %，16 ms 时更大  {_flag(ok)}")
    return ok, fast, slow


def check_inertia(fc: int) -> Tuple[bool, List[Tuple[str, Trace]]]:
    print("[4] 电机的 J 偏 ±30 %，PI 参数不变，同样的小阶跃")
    ok, traces = True, []
    for name, scale in (("J −30 %", 0.7), ("J +30 %", 1.3)):
        tr, over, swing = small_step(fc, j_scale=scale)
        good = _within_limit(tr) and over < 60.0 and swing < 8.0
        ok = ok and good
        traces.append((name, tr))
        print(f"    {name}：超调 {over:.0f} %，最后还摆 ±{swing:.1f} rpm  {_flag(good)}")
    return ok, traces


def check_ramped(fc: int, accel: float) -> Tuple[bool, Trace, Trace]:
    ramp_s = 500.0 / accel
    print(f"[5] 0 → 500 rpm，斜坡 {accel:g} rpm/s（用 {ramp_s * 1e3:.0f} ms），{SEEDS} 次")
    first, overs, ok = [], [], True
    for name, gain in (("没有前馈", 0.0), ("有前馈　", ACCEL_FF)):
        runs = [simulate(lambda t: 500.0, ramp_s + 0.6, fc, accel=accel, accel_ff=gain, seed=s)
                for s in range(SEEDS)]
        during, end = runs[0].part(0.0, ramp_s), runs[0].part(ramp_s + 0.3, ramp_s + 0.6)
        over = [tr.rpm.max() / 5.0 - 100.0 for tr in runs]
        mean = np.mean([tr.rpm[end].mean() for tr in runs])
        ahead = max(np.nanmax((tr.rpm - tr.command)[during]) for tr in runs)
        ok = ok and _within_limit(*runs) and max(over) < 10.0 and abs(mean / 500.0 - 1.0) < 0.01 and ahead < 60.0
        print(f"    {name}：超调平均 {np.mean(over):.1f} %，最大 {max(over):.1f} %；稳定后平均 {mean:.1f} rpm，"
              f"转速抖 {np.mean([tr.rpm[end].std() for tr in runs]):.1f} rpm，"
              f"iq 抖 {np.mean([tr.iq[end].std() for tr in runs]) * 1e3:.1f} mA")
        first.append(runs[0])
        overs.append(np.mean(over))
    if np.array_equal(first[0].rpm, first[1].rpm):
        print("    两次完全一样：accel_ff 还没用上")
        ok = False
    elif overs[1] > max(overs[0] - 1.5, 5.0):
        print("    前馈没有让超调变小")
        ok = False
    print(f"    要求：超调 < 10 %，平均误差 < 1 %，加速时不比命令快 60 rpm 以上，有前馈时超调更小  {_flag(ok)}")
    return ok, first[0], first[1]


def check_running_start(fc: int, accel: float) -> Tuple[bool, Trace]:
    tr = simulate(lambda t: 300.0, 0.4, fc, accel=accel, rpm0=300.0, leftover=-0.8 * IQ_MAX,
                  accel_ff=ACCEL_FF)
    speed = tr.rpm[tr.part(0.0, 0.4)]
    ok = _within_limit(tr) and speed.min() > 250.0 and speed.max() < 350.0
    print("[6] 电机已经在 300 rpm 转着，这时启动速度环，目标也是 300 rpm；"
          f"积分器里留着上次的 {-0.8 * IQ_MAX * 1e3:.0f} mA")
    print(f"    转速在 {speed.min():.0f} 到 {speed.max():.0f} rpm 之间")
    print(f"    要求：250 到 350 rpm 之间  {_flag(ok)}")
    if not ok:
        print("    看 out/speed_sim.png 的第 6 张图，再看 start()：斜坡和积分器从哪里开始？")
    return ok, tr


BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"


def plot(fc: int, accel: float, windup, window, inertia, ramped, running: Trace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    (ax_wu, ax_win, ax_j), (ax_iq, ax_ramp, ax_run) = axes

    def draw(ax, tr: Trace, y: np.ndarray, color: str, label: str, **kw) -> None:
        ax.plot(tr.t[::10] * 1e3, y[::10], lw=kw.pop("lw", 1.8), color=color, label=label, **kw)

    def level(ax, xs, ys, label="目标") -> None:
        ax.plot(xs, ys, color=MUTED, ls="--", lw=1.0, label=label, zorder=1)

    for tr, color, name in ((windup[0], BLUE, "有抗饱和"), (windup[1], ORANGE, "没有抗饱和")):
        draw(ax_wu, tr, tr.rpm, color, name)
        draw(ax_iq, tr, tr.iq * 1e3, color, name)
    level(ax_wu, [0, 600], [500, 500])
    ax_wu.set_title("[2] 0 → 500 rpm，不用斜坡")
    level(ax_iq, [0, 600], [100, 100], "上限")
    ax_iq.set_title("[2] 同一过程的 iq")

    step_x = [200, STEP_AT * 1e3, STEP_AT * 1e3, 800]
    for tr, color, name in ((window[0], BLUE, "测速窗口 4 ms"), (window[1], ORANGE, "测速窗口 16 ms")):
        draw(ax_win, tr, tr.rpm, color, name)
    ax_win.set_title("[3] 300 → 350 rpm，换测速窗口")
    for (name, tr), color in zip(inertia, (BLUE, ORANGE)):
        draw(ax_j, tr, tr.rpm, color, name)
    ax_j.set_title("[4] 300 → 350 rpm，J 偏 ±30 %")
    for ax in (ax_win, ax_j):
        level(ax, step_x, [300, 300, 350, 350])
        ax.set_xlim(200, 800)

    draw(ax_ramp, ramped[0], ramped[0].command, MUTED, "斜坡的命令", lw=1.0, ls="--")
    for tr, color, name in ((ramped[1], BLUE, "有加速度前馈"), (ramped[0], ORANGE, "没有前馈")):
        draw(ax_ramp, tr, tr.rpm, color, name)
    ax_ramp.set_title(f"[5] 0 → 500 rpm，斜坡 {accel:g} rpm/s")
    draw(ax_run, running, running.command, MUTED, "斜坡的命令", lw=1.0, ls="--")
    draw(ax_run, running, running.rpm, BLUE, "真实转速")
    ax_run.set_ylim(min(250.0, running.rpm.min() - 20.0), max(350.0, running.rpm.max() + 20.0))
    ax_run.set_title("[6] 在 300 rpm 时启动速度环")

    for ax in axes.flat:
        ax.set_xlabel("时间 (ms)", color=MUTED)
        ax.set_ylabel("iq (mA)" if ax is ax_iq else "转速 (rpm)", color=MUTED)
        ax.tick_params(colors=MUTED)
        ax.title.set_color(INK)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, labelcolor=MUTED)
    fig.suptitle(f"速度环仿真，带宽 {fc} Hz，M1 空转", color=INK)
    fig.tight_layout()
    PNG.parent.mkdir(exist_ok=True)
    fig.savefig(PNG, dpi=130)
    plt.close(fig)
    print(f"图：{PNG}")


def main() -> int:
    parser = argparse.ArgumentParser(description="S5 速度环仿真")
    parser.add_argument("--fc", type=int, choices=sorted(GAINS), default=20, help="速度环带宽 (Hz)")
    parser.add_argument("--accel", type=float, default=5000.0, help="检查 5、6 的斜坡 (rpm/s)")
    args = parser.parse_args()
    if not 100.0 <= args.accel <= 1e6:
        parser.error("--accel 要在 100 到 1e6 之间")

    try:
        ok = [check_ramp()]
        good, *windup = check_windup(args.fc)
        ok.append(good)
        good, *window = check_window(args.fc)
        ok.append(good)
        good, inertia = check_inertia(args.fc)
        ok.append(good)
        good, *ramped = check_ramped(args.fc, args.accel)
        ok.append(good)
        good, running = check_running_start(args.fc, args.accel)
        ok.append(good)
    except NotImplementedError as exc:
        print(exc)
        return 1
    plot(args.fc, args.accel, windup, window, inertia, ramped, running)
    print("全部通过" if all(ok) else "有检查没通过：" + "、".join(f"[{i}]" for i, g in enumerate(ok, 1) if not g))
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
