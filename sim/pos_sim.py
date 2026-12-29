"""S5 步骤 ⑦：位置环的仿真外壳。规划器和位置环在 pos_loop.py，由学习者自己写。

    /config/Desktop/code/foclearn/.venv/bin/python pos_sim.py [--fp 5] [--fc 20]

电机、传感器误差、测速、电流环和 speed_sim.py 一样，另外加上 2026-12-29 实测的齿槽转矩
（每圈 14、24、36、84 次）。角度读数累加成多圈，换算成度。

停得准不准，按传感器读到的角度判断（10 次平均），因为控制器只看得到它，板上也只能看它。
传感器自己的误差（约 ±0.4°）控制器管不了，真实误差只打印出来参考。

七项检查：
    1. 规划器单独检查，不接电机。
    2. 位置环单独检查，不接电机：启动值、符号、单位。
    3. 0 → 90°，最高 300 rpm，加速度 5000 rpm/s，然后停住 0.5 s。
    4. 停住时用外力推 0.2 s 再松开。
    5. 走到一半，目标从 360° 改成 −45°。
    6. 电机还在 150 rpm 转着，这时启动位置环，目标是启动时的角度。
    7. 按住转子，等规划走完 720° 再松手：转速不能冲得太高（板上 857 rpm 跳闸）。
输出：out/pos_sim.png
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
from collections import deque
from typing import Callable, Deque, List, Tuple

import numpy as np

from chain import _configure_matplotlib_fonts
from current_pi import CurrentPi
from pmsm import Pmsm
from pos_loop import PositionController, TrapezoidPlanner
from speed_est import COUNTS_PER_REV, MMethod
from speed_loop import TS, SpeedController
from speed_sim import (ACCEL_FF, DELAY_SUBSTEPS, DT, FC_I, FILTER_BEATS, FRICTION, GAINS, IQ_MAX, J, KT, LS,
                       POLE_PAIRS, PRE_ROLL_S, PSI, READ_EVERY, RPM, RS, SUBSTEPS, TS_I, U_MAX, USE_AFTER, _flag,
                       read_angle)

PNG = pathlib.Path(__file__).parent / "out" / "pos_sim.png"
COGGING = ((14, 0.220e-3, 173.0), (24, 0.162e-3, 27.0), (36, 0.101e-3, 93.0), (84, 0.033e-3, 5.0))
                                        # 每圈几次，幅度 (N·m)，相位 (度)，±30 rpm 实测
NOISE = 0.3                             # 读数噪声 (格)。静止实测连同取整共 0.37 格，比转动时的 1.2 小
V_MAX, ACCEL = 300.0, 5000.0            # rpm，rpm/s
SPEED_RAMP = 50000.0                    # 速度环自己的斜坡 (rpm/s)，板上允许的最大值
MAX_COMMAND = 400.0                     # 位置环给速度环的命令上限 (rpm)：规划 300，追误差 100
SEEDS = 4                               # 换几个起始角度和噪声


class Trace:
    """每 50 µs 一点。t = 0 时启动位置环，角度从启动时算起。"""

    def __init__(self, n: int) -> None:
        self.t = (np.arange(n) * TS_I) - PRE_ROLL_S
        self.deg = np.zeros(n)              # 真实角度，控制器看不到
        self.seen = np.full(n, np.nan)      # 传感器读到的角度，10 次平均
        self.rpm = np.zeros(n)              # 真实转速
        self.iq = np.zeros(n)               # 真实电流 (A)
        self.plan_deg = np.full(n, np.nan)  # 规划的角度，启动前没有
        self.plan_rpm = np.full(n, np.nan)
        self.iq_ref_peak = 0.0

    def part(self, start: float, end: float) -> np.ndarray:
        return (self.t >= start) & (self.t < end)


def cogging(theta: float) -> float:
    return sum(a * math.cos(n * theta + math.radians(p)) for n, a, p in COGGING)


def simulate(target: Callable[[float], float], duration: float, fp: float, fc: int, rpm0: float = 0.0,
             push: Callable[[float], float] = lambda t: 0.0, seed: int = 0, controller=PositionController,
             held: Callable[[float], bool] = lambda t: False) -> Trace:
    """target: 时间 (s) -> 目标角度 (度，从启动时算起)。push: 时间 (s) -> 外力矩 (N·m)。

    held: 时间 (s) -> 转子是不是被手按住不动。

    controller: 换成 test_pos_sil.py 里的类，就由 C 版控制电机。
    """
    rng = np.random.default_rng(seed)
    motor = Pmsm(Pn=POLE_PAIRS, Rs=RS, Ld=LS, Lq=LS, psi_f=PSI, J=J)
    motor.reset(omega_m=rpm0 / RPM)
    kp, ki = GAINS[fc]
    speed = SpeedController(kp, ki, IQ_MAX, SPEED_RAMP, True, ACCEL_FF)
    loop = controller(2.0 * math.pi * fp, TrapezoidPlanner(V_MAX, ACCEL), speed, MAX_COMMAND)
    wc = 2.0 * math.pi * FC_I
    pi_d, pi_q = (CurrentPi(LS * wc, RS * wc * TS_I) for _ in range(2))
    meter = MMethod(4)

    n = int(round((duration + PRE_ROLL_S) / TS_I))
    tr = Trace(n)
    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    past = [theta - motor.omega_m * TS_I * k for k in range(8)]
    sample, use_at, started = 0, -1, False
    last_raw, turns_deg, zero_deg, zero_true = None, 0.0, 0.0, 0.0
    rpm, iq_ref, ud = rpm0, 0.0, 0.0
    reads: Deque[float] = deque(maxlen=10)
    uq = ud_new = uq_new = motor.omega_e * PSI

    for k in range(n):
        now = float(tr.t[k])
        if k % READ_EVERY == 0:
            whole = int(FILTER_BEATS)
            frac = FILTER_BEATS - whole
            sample = read_angle(past[whole] * (1.0 - frac) + past[whole + 1] * frac, rng, NOISE)
            use_at, read_ms = k + USE_AFTER, k * TS_I * 1e3
        if k == use_at:
            rpm = meter.step(read_ms, sample)
            if last_raw is not None:
                half = COUNTS_PER_REV // 2
                turns_deg += ((sample - last_raw + half) % COUNTS_PER_REV - half) * 360.0 / COUNTS_PER_REV
            last_raw = sample
            if now >= 0.0:
                if not started:
                    zero_deg, zero_true = turns_deg, theta
                    speed.pi.integral = -0.8 * IQ_MAX       # 模仿上一次运行留下的值
                    loop.start(0.0, rpm)
                    started = True
                reads.append(turns_deg - zero_deg)
                iq_ref = loop.step(target(now), reads[-1], rpm)
                tr.iq_ref_peak = max(tr.iq_ref_peak, abs(iq_ref))

        omega_e = rpm / RPM * POLE_PAIRS
        ud_new = pi_d.step(0.0, motor.id, U_MAX, -omega_e * LS * iq_ref)
        uq_new = pi_q.step(iq_ref, motor.iq, U_MAX, omega_e * PSI)
        outside = cogging(theta) + push(now)
        held_now = held(now)
        for sub in range(SUBSTEPS):
            if sub == DELAY_SUBSTEPS:
                ud, uq = ud_new, uq_new
            before, torque = motor.omega_m, motor.te + outside
            if before == 0.0 and abs(torque) <= FRICTION:
                load = torque                           # 推不动，停着
            else:
                load = math.copysign(FRICTION, before if before != 0.0 else torque)
            motor.step(ud, uq, DT, load - outside)
            if before * motor.omega_m < 0.0:
                motor.omega_m = 0.0                     # 摩擦只能让它停，不能让它倒转
            if not started:
                motor.omega_m = rpm0 / RPM              # 启动前转速保持不变
            elif held_now:
                motor.omega_m = 0.0
            theta += motor.omega_m * DT
        past.insert(0, theta)
        past.pop()
        tr.deg[k] = math.degrees(theta - zero_true) if started else np.nan
        tr.rpm[k], tr.iq[k] = motor.omega_m * RPM, motor.iq
        if started:
            tr.plan_deg[k], tr.plan_rpm[k] = loop.planner.position, loop.planner.velocity
            tr.seen[k] = sum(reads) / len(reads)
    return tr


def within_limit(*traces: Trace) -> bool:
    if all(tr.iq_ref_peak <= IQ_MAX + 1e-9 for tr in traces):
        return True
    print("    iq 命令超过了上限")
    return False


def walk(target: Callable[[int], float], steps: int, position: float = 0.0,
         velocity: float = 0.0) -> Tuple[np.ndarray, np.ndarray, bool]:
    """只跑规划器。返回每一步的角度、转速，和"返回值与 self 里存的是否一样"。"""
    planner = TrapezoidPlanner(V_MAX, ACCEL)
    planner.start(position, velocity)
    p, v, same = [position], [velocity], True
    for k in range(steps):
        got = planner.step(target(k))
        same = same and got == (planner.position, planner.velocity)
        p.append(got[0])
        v.append(got[1])
    return np.array(p), np.array(v), same


def check_planner() -> Tuple[bool, List[Tuple[str, np.ndarray, np.ndarray]]]:
    print(f"[1] 规划器，最高 {V_MAX:g} rpm，{ACCEL:g} rpm/s，每步最多变 {ACCEL * TS:g} rpm")
    ok, curves = True, []

    def judge(name: str, target: Callable[[int], float], steps: int, peak: float, time_ms: float,
              over: float = 0.2, **kw) -> None:
        nonlocal ok
        p, v, same = walk(target, steps, **kw)
        end = target(steps - 1)
        moving = np.flatnonzero((np.abs(p - end) > 1e-6) | (np.abs(v) > 1e-6))
        arrive = moving[-1] + 1 if len(moving) else 0
        beyond = max(0.0, ((p - end) * (1.0 if end >= p[0] else -1.0)).max())
        faults = []
        if not np.all(np.isfinite(p)) or not np.all(np.isfinite(v)):
            faults.append("出现 NaN 或无穷大")
        if np.abs(v).max() > V_MAX + 1e-6:
            faults.append(f"最高到 {np.abs(v).max():.0f} rpm，超过上限")
        if np.abs(np.diff(v)).max() > ACCEL * TS * 1.001 + 1e-6:
            faults.append(f"转速一步变了 {np.abs(np.diff(v)).max():.1f} rpm")
        mean_v = (v[1:] + v[:-1]) / 2.0
        if np.abs(np.diff(p) - mean_v * 6.0 * TS).max() > 0.1:       # 最后一步可以直接停到目标上
            faults.append("角度的变化和转速对不上（1 rpm = 6 °/s）")
        if arrive >= steps:
            faults.append(f"没有停在目标上，最后是 {p[-1]:.3f}°、{v[-1]:.2f} rpm")
        elif not -5.0 <= arrive - time_ms <= 20.0:
            faults.append(f"用了 {arrive} ms，应该约 {time_ms:.0f} ms")
        if beyond > over:
            half_step = np.abs(v).max() * 6.0 * TS / 2.0
            hint = f"，约等于最高转速走半步的路（{half_step:.2f}°）：刹车总是晚了一点" if abs(beyond - half_step) < 0.15 else ""
            faults.append(f"冲过目标 {beyond:.2f}°{hint}")
        if abs(np.abs(v).max() - peak) > 8.0:
            faults.append(f"最高 {np.abs(v).max():.0f} rpm，应该约 {peak:.0f} rpm")
        if not same:
            faults.append("返回值和 self.position、self.velocity 不一样")
        ok = ok and not faults
        print(f"    {name}：最高 {np.abs(v).max():.0f} rpm，{arrive} ms  {_flag(not faults)}")
        for f in faults:
            print(f"        {f}")
        curves.append((name, p, v))

    judge("0 → 90°（你手算过）", lambda k: 90.0, 400, 273.9, 109.5)
    judge("0 → 720°", lambda k: 720.0, 900, 300.0, 460.0)
    judge("0 → −90°", lambda k: -90.0, 400, 273.9, 109.5)
    judge("0 → 0.5°，路程很短", lambda k: 0.5, 100, 20.4, 8.2)
    judge("10° 处目标就是 10°：不动", lambda k: 10.0, 20, 0.0, 0.0, position=10.0)
    judge("走 100 ms 后目标从 360° 改成 −45°", lambda k: 360.0 if k < 100 else -45.0, 900, 300.0, 345.0)
    judge("启动时已经有 150 rpm，目标 0°", lambda k: 0.0, 400, 150.0, 72.4, over=20.0, velocity=150.0)
    return ok, curves


class SpeedProbe(SpeedController):
    """记下位置环交给速度环的东西，其他和速度环一样。"""

    def __init__(self, fc: int) -> None:
        super().__init__(*GAINS[fc], IQ_MAX, SPEED_RAMP, True, ACCEL_FF)
        self.started_at = None
        self.command = None

    def start(self, measured_rpm: float) -> None:
        self.started_at = measured_rpm
        super().start(measured_rpm)

    def step(self, target_rpm: float, measured_rpm: float) -> float:
        self.command = target_rpm
        return super().step(target_rpm, measured_rpm)


def check_controller(fp: float, fc: int) -> bool:
    print("[2] 位置环，不接电机")

    def begin(deg: float, rpm: float) -> Tuple[PositionController, SpeedProbe]:
        speed = SpeedProbe(fc)
        speed.pi.integral = 0.05
        loop = PositionController(2.0 * math.pi * fp, TrapezoidPlanner(V_MAX, ACCEL), speed, MAX_COMMAND)
        loop.start(deg, rpm)
        return loop, speed

    loop, speed = begin(400.0, 60.0)
    cases = [("启动时，规划从测到的 400° 和 60 rpm 开始",
              (loop.planner.position, loop.planner.velocity) == (400.0, 60.0), ""),
             ("启动时，速度环也启动，积分器清零", speed.started_at == 60.0 and speed.pi.integral == 0.0, "")]
    for behind in (3.0, -3.0):
        loop, speed = begin(400.0, 0.0)
        iq = loop.step(400.0, 400.0 - behind, 0.0)
        want = loop.k_pos * math.radians(behind) * RPM
        good = speed.command is not None and math.isclose(speed.command, want, rel_tol=1e-6) and iq * behind > 0.0
        cases.append((f"目标 400°，测到 {400.0 - behind:g}°：速度命令 {want:.1f} rpm，iq {'为正' if behind > 0 else '为负'}", good,
                      "" if good else f"        得到 {speed.command} rpm，iq {iq * 1e3:.1f} mA"))
    for behind in (720.0, -720.0):
        loop, speed = begin(400.0, math.copysign(V_MAX, behind))
        loop.step(400.0 + 5.0 * behind, 400.0 - behind, 0.0)
        want = math.copysign(MAX_COMMAND, behind)
        good = speed.command is not None and math.isclose(speed.command, want, rel_tol=1e-6)
        cases.append((f"规划走在 {math.copysign(V_MAX, behind):g} rpm，转子落后 720°：速度命令限制在 {want:g} rpm", good,
                      "" if good else f"        得到 {speed.command:.0f} rpm"))
    for name, good, note in cases:
        print(f"    {name}  {_flag(good)}")
        if note:
            print(note)
    return all(good for _, good, _ in cases)


def check_move(fp: float, fc: int) -> Tuple[bool, Trace]:
    runs = [simulate(lambda t: 90.0, 0.75, fp, fc, seed=s) for s in range(SEEDS)]
    print(f"[3] 0 → 90°，然后停住，{SEEDS} 次")
    move, hold = runs[0].part(0.002, 0.11), runs[0].part(0.45, 0.75)
    follow = max(np.abs(tr.deg - tr.plan_deg)[move].max() for tr in runs)
    over = max(np.nanmax(tr.seen) for tr in runs) - 90.0
    error = max(np.abs(tr.seen[hold] - 90.0).max() for tr in runs)
    swing = max(np.ptp(tr.deg[hold]) for tr in runs)
    true = max(np.abs(tr.deg[hold] - 90.0).max() for tr in runs)
    arrive = max(tr.t[np.flatnonzero(np.abs(tr.seen - 90.0) > 0.5)[-1]] for tr in runs)
    ok = within_limit(*runs) and follow < 8.0 and over < 1.0 and error < 0.5 and swing < 0.3
    print(f"    路上最多落后或超前规划 {follow:.1f}°，冲过头 {over:.2f}°，进入 ±0.5° 用 {arrive * 1e3:.0f} ms")
    print(f"    停住后误差最大 {error:.2f}°（真实 {true:.2f}°），晃动 {swing:.2f}°，iq 命令最大 {max(tr.iq_ref_peak for tr in runs) * 1e3:.0f} mA")
    print(f"    要求：路上差 < 8°，冲过头 < 1°，停住误差 < 0.5°，晃动 < 0.3°  {_flag(ok)}")
    return ok, runs[0]


PUSH_START, PUSH_END, PUSH_TORQUE = 0.05, 0.25, 2.5e-3


def check_push(fp: float, fc: int) -> Tuple[bool, Trace]:
    push = lambda t: PUSH_TORQUE if PUSH_START <= t < PUSH_END else 0.0
    runs = [simulate(lambda t: 0.0, 1.0, fp, fc, push=push, seed=s) for s in range(SEEDS)]
    print(f"[4] 停住时用 {PUSH_TORQUE * 1e3:g} mN·m 推 0.2 s，再松开（摩擦能顶住 {FRICTION * 1e3:.1f}）")
    pushed = max(np.nanmax(tr.seen) for tr in runs)
    back = max(-np.nanmin(tr.seen) for tr in runs)
    end = runs[0].part(0.7, 1.0)
    error = max(np.abs(tr.seen[end]).max() for tr in runs)
    ok = within_limit(*runs) and pushed < 40.0 and error < 0.5
    print(f"    最多推开 {pushed:.1f}°，松手后反方向冲过 {back:.1f}°，最后误差 {error:.2f}°")
    print(f"    要求：推开 < 40°，最后误差 < 0.5°  {_flag(ok)}")
    return ok, runs[0]


def check_change(fp: float, fc: int) -> Tuple[bool, Trace]:
    tr = simulate(lambda t: 360.0 if t < 0.1 else -45.0, 1.0, fp, fc)
    end = tr.part(0.8, 1.0)
    error = np.abs(tr.seen[end] + 45.0).max()
    jump = np.nanmax(np.abs(np.diff(tr.plan_rpm)))
    ok = within_limit(tr) and error < 0.5 and jump <= ACCEL * TS * 1.001 + 1e-6 and np.nanmin(tr.seen) > -46.0
    print("[5] 走 100 ms 后，目标从 360° 改成 −45°")
    print(f"    最远到 {np.nanmax(tr.deg):.0f}°，最低 {np.nanmin(tr.seen):.1f}°，规划的转速每步最多变 {jump:.1f} rpm，最后误差 {error:.2f}°")
    print(f"    要求：转速不跳，冲过头 < 1°，最后误差 < 0.5°  {_flag(ok)}")
    return ok, tr


def check_running_start(fp: float, fc: int) -> Tuple[bool, Trace]:
    tr = simulate(lambda t: 0.0, 0.7, fp, fc, rpm0=150.0)
    end, early = tr.part(0.5, 0.7), tr.part(0.0, 0.01)
    error = np.abs(tr.seen[end]).max()
    first = np.nanmax(np.abs(tr.plan_rpm[early] - 150.0))
    ok = within_limit(tr) and error < 0.5 and first < 60.0 and np.nanmax(tr.deg) < 25.0
    print("[6] 电机还在 150 rpm 转着，这时启动位置环，目标是启动时的角度；速度环的积分器里留着上次的 −80 mA")
    print(f"    最远冲出 {np.nanmax(tr.deg):.1f}°，最后误差 {error:.2f}°，规划的转速从 {tr.plan_rpm[np.flatnonzero(~np.isnan(tr.plan_rpm))[0]]:.0f} rpm 开始")
    print(f"    要求：规划从现在的转速接着走，冲出 < 25°，最后误差 < 0.5°  {_flag(ok)}")
    return ok, tr


HELD_UNTIL = 0.6


def check_held(fp: float, fc: int) -> Tuple[bool, Trace]:
    tr = simulate(lambda t: 720.0, 1.7, fp, fc, held=lambda t: t < HELD_UNTIL)
    end = tr.part(1.4, 1.7)
    error = np.abs(tr.seen[end] - 720.0).max()
    fastest, over = np.nanmax(np.abs(tr.rpm)), np.nanmax(tr.seen) - 720.0
    ok = within_limit(tr) and fastest < 1.1 * MAX_COMMAND and over < 1.0 and error < 0.5
    print(f"[7] 按住转子 {HELD_UNTIL:g} s，规划已经走完 720°，然后松手")
    print(f"    松手后最高 {fastest:.0f} rpm（板上 857 rpm 跳闸），冲过头 {over:.2f}°，最后误差 {error:.2f}°")
    print(f"    要求：最高 < {1.1 * MAX_COMMAND:.0f} rpm，冲过头 < 1°，最后误差 < 0.5°  {_flag(ok)}")
    return ok, tr


BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"


def plot(fp: float, fc: int, curves, move: Trace, push: Trace, change: Trace, running: Trace, held: Trace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(19, 8.5))
    (ax_plan, ax_deg, ax_rpm, ax_held), (ax_push, ax_change, ax_run, ax_back) = axes
    for (name, _, v), color in zip((curves[0], curves[1]), (BLUE, ORANGE)):
        ax_plan.plot(np.arange(len(v)), v, color=color, lw=1.8, label=name.split("（")[0])
    ax_plan.set_xlim(0, 520)
    ax_plan.set_title("[1] 规划的转速：短路程是三角形")

    def pair(ax, tr: Trace, plan: np.ndarray, real: np.ndarray) -> None:
        ax.plot(tr.t[::10] * 1e3, real[::10], color=BLUE, lw=1.8, label="真实")
        ax.plot(tr.t[::10] * 1e3, plan[::10], color=MUTED, lw=1.2, ls="--", label="规划")

    pair(ax_deg, move, move.plan_deg, move.deg)
    ax_deg.set_xlim(0, 300)
    ax_deg.set_title("[3] 0 → 90° 的角度")
    pair(ax_rpm, move, move.plan_rpm, move.rpm)
    ax_rpm.set_xlim(0, 300)
    ax_rpm.set_title("[3] 0 → 90° 的转速")
    pair(ax_push, push, push.plan_deg, push.deg)
    ax_push.axvspan(PUSH_START * 1e3, PUSH_END * 1e3, color=GRID, zorder=0, label="外力")
    ax_push.set_xlim(0, 700)
    ax_push.set_title(f"[4] 停住时用 {PUSH_TORQUE * 1e3:g} mN·m 推 0.2 s")
    pair(ax_change, change, change.plan_deg, change.deg)
    ax_change.set_xlim(0, 800)
    ax_change.set_title("[5] 中途把目标从 360° 改成 −45°")
    pair(ax_run, running, running.plan_deg, running.deg)
    ax_run.set_xlim(0, 400)
    ax_run.set_title("[6] 在 150 rpm 时启动")
    pair(ax_back, held, held.plan_deg, held.deg)
    ax_back.set_title("[7] 按住 0.6 s 再松手：角度")
    pair(ax_held, held, held.plan_rpm, held.rpm)
    ax_held.set_title("[7] 按住 0.6 s 再松手：转速")
    for ax in (ax_back, ax_held):
        ax.axvspan(0, HELD_UNTIL * 1e3, color=GRID, zorder=0)
        ax.set_xlim(0, 1400)
    for ax in axes.flat:
        ax.set_xlabel("时间 (ms)", color=MUTED)
        ax.set_ylabel("转速 (rpm)" if ax in (ax_plan, ax_rpm, ax_held) else "角度 (°)", color=MUTED)
        ax.tick_params(colors=MUTED)
        ax.title.set_color(INK)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, labelcolor=MUTED)
    fig.suptitle(f"位置环仿真，位置环 {fp:g} Hz，速度环 {fc} Hz，M1 空转，有齿槽", color=INK)
    fig.tight_layout()
    PNG.parent.mkdir(exist_ok=True)
    fig.savefig(PNG, dpi=130)
    plt.close(fig)
    print(f"图：{PNG}")


def main() -> int:
    parser = argparse.ArgumentParser(description="S5 位置环仿真")
    parser.add_argument("--fp", type=float, default=5.0, help="位置环带宽 (Hz)，Kpos = 2π × fp")
    parser.add_argument("--fc", type=int, choices=sorted(GAINS), default=20, help="速度环带宽 (Hz)")
    args = parser.parse_args()
    if not 0.5 <= args.fp <= 50.0:
        parser.error("--fp 要在 0.5 到 50 之间")
    try:
        good, curves = check_planner()
        ok, traces = [good], []
        if not good:
            print("规划器没通过，先改它，位置环等它通过再跑")
            return 1
        ok.append(check_controller(args.fp, args.fc))
        for check in (check_move, check_push, check_change, check_running_start, check_held):
            good, tr = check(args.fp, args.fc)
            ok.append(good)
            traces.append(tr)
    except NotImplementedError as exc:
        print(exc)
        return 1
    plot(args.fp, args.fc, curves, *traces)
    print("全部通过" if all(ok) else "有检查没通过：" + "、".join(f"[{i}]" for i, g in enumerate(ok, 1) if not g))
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
