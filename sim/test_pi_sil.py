"""S4 步骤 ①：SIL，C 版电流 PI（focpi.c）与 Python 版（current_pi.py）对比。

1. 随机单拍：10000 组随机的积分器、给定、测量、前馈、上限，比较输出和新的积分器。
2. 规则：不和 Python 比，直接检查限幅、抗饱和、上限为 0、参数错误时的行为。
   两个版本犯同样的错时，第 1 项发现不了。
3. 闭环：同一个电机模型，两个版本各跑一遍，电流曲线最大相差 < 0.01 mA。

运行：.venv/bin/python sim/test_pi_sil.py
"""

from __future__ import annotations

import ctypes
import math
import random
import sys
from typing import Callable, List, Tuple

import cfoc
from current_pi import CurrentPi
from pi_step import DELAY_STEPS, DT, LS, RS, TS_STEPS, gains
from pmsm import Pmsm

N_RANDOM = 10000
SEED = 20261228
FC = 1000.0             # 带宽 (Hz)
TOL_BEAT = 1e-5         # 单拍允许误差 (V)
EDGE = 1e-5             # 离限幅边界这么近时跳过 (V)：float 舍入可能让两边判断不同
TOL_CURRENT = 1e-5      # 闭环电流允许误差 (A)


def _f32(v: float) -> float:
    return ctypes.c_float(v).value


def _flag(ok: bool) -> str:
    return "OK" if ok else "FAIL"


def random_beats() -> bool:
    rng = random.Random(SEED)
    kp, ki_ts = (_f32(v) for v in gains(FC))
    py, c = CurrentPi(kp, ki_ts), cfoc.CurrentPi(kp, ki_ts)
    worst_out = worst_int = 0.0
    saturated = skipped = 0

    for _ in range(N_RANDOM):
        integral, ref, meas, ff, u_max = (_f32(v) for v in (
            rng.uniform(-3.0, 3.0), rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5),
            rng.uniform(-2.0, 2.0), rng.uniform(0.0, 6.9)))
        total = kp * (ref - meas) + integral + ff
        if abs(abs(total) - u_max) < EDGE:
            skipped += 1
            continue
        saturated += abs(total) > u_max
        py.integral = c.integral = integral
        out_py = py.step(ref, meas, u_max, ff)
        out_c = c.step(ref, meas, u_max, ff)
        worst_out = max(worst_out, abs(out_c - out_py))
        worst_int = max(worst_int, abs(c.integral - py.integral))

    ok = worst_out < TOL_BEAT and worst_int < TOL_BEAT
    print(f"[1] {N_RANDOM} 组随机单拍（饱和 {saturated} 组，跳过 {skipped} 组），最大误差：")
    print(f"    输出 {worst_out:.2e} V，积分器 {worst_int:.2e} V  {_flag(ok)}")
    return ok


def rules() -> bool:
    """每条规则：起始积分器、给定、测量、上限、前馈 -> 期望的输出和积分器变化方向。"""
    kp, ki_ts = gains(FC)
    cases = [
        # 名称, 积分器, 给定, 测量, 上限, 前馈, 期望输出, 积分器方向（0 不变，-1 变小，+1 变大）
        ("不饱和，前馈直接加到输出", 0.0, 0.1, 0.1, 5.0, 1.0, 1.0, 0),
        ("前馈占满上限，误差为正：不再积分", 0.0, 0.1, 0.0, 1.0, 1.5, 1.0, 0),
        ("前馈占满上限，误差为负：往回积分", 0.0, -0.05, 0.0, 1.0, 1.5, 1.0, -1),
        ("负向饱和，误差为负：不再积分", 0.0, -0.1, 0.0, 1.0, -1.5, -1.0, 0),
        ("负向饱和，误差为正：往回积分", 0.0, 0.05, 0.0, 1.0, -1.5, -1.0, 1),
        ("上限为 0：输出 0，不再积分", 0.5, 0.1, 0.0, 0.0, 0.0, 0.0, 0),
    ]
    ok = True
    print("[2] 规则（C 版）：")
    for name, integral, ref, meas, u_max, ff, want, direction in cases:
        pi = cfoc.CurrentPi(kp, ki_ts)
        pi.integral = integral
        out = pi.step(ref, meas, u_max, ff)
        change = pi.integral - _f32(integral)
        sign = 0 if abs(change) < 1e-7 else int(math.copysign(1, change))
        good = abs(out - want) < TOL_BEAT and sign == direction
        ok = ok and good
        print(f"    {name}：输出 {out:.3f} V，积分器 {change:+.4f} V  {_flag(good)}")

    for name, u_max in (("上限 −1 V", -1.0), ("上限 nan", math.nan)):
        pi = cfoc.CurrentPi(kp, ki_ts)
        pi.integral = 0.5
        ret, out = pi.step_raw(0.1, 0.0, u_max)
        good = ret == cfoc.FOCPI_ERR_PARAM and pi.integral == 0.5 and math.isnan(out)
        ok = ok and good
        print(f"    {name}：返回 {ret}，积分器和输出不变  {_flag(good)}")

    nulls = cfoc.pi_null_returns()
    good = all(ret == cfoc.FOCPI_ERR_NULL for ret in nulls)
    ok = ok and good
    print(f"    空指针：返回 {nulls}  {_flag(good)}")
    return ok


def run_loop(pi, ref: Callable[[float], float], u_max: Callable[[float], float],
             emf: float, ff: float, duration: float) -> List[float]:
    """单轴闭环，时序同 pi_step.simulate()；emf 是和输出电压相减的恒定反电动势 (V)。"""
    motor = Pmsm(Pn=7, Rs=RS, Ld=LS, Lq=LS, psi_f=0.0035, J=3.7e-6)
    pi.reset()
    u_new = u_now = 0.0
    trace = []
    for n in range(int(round(duration / DT))):
        phase = n % TS_STEPS
        if phase == 0:
            t = n * DT
            u_new = pi.step(ref(t), motor.id, u_max(t), ff)
            trace.append(motor.id)
        if phase == DELAY_STEPS:
            u_now = u_new
        motor.step(ud=u_now - emf, uq=0.0, dt=DT)
    return trace


def closed_loop() -> bool:
    kp, ki_ts = gains(FC)
    cases: List[Tuple[str, Callable[[float], float], Callable[[float], float], float, float]] = [
        ("0.3 A 阶跃", lambda t: 0.3, lambda t: 6.9, 0.0, 0.0),
        ("上限 0.6 V，0.3 → 0.1 A", lambda t: 0.3 if t < 5e-3 else 0.1, lambda t: 0.6, 0.0, 0.0),
        ("上限 2.5 → 0.6 V，再降到 0.21 A", lambda t: 0.3 if t < 10e-3 else 0.21,
         lambda t: 2.5 if t < 5e-3 else 0.6, 0.0, 0.0),
        ("反电动势和前馈都是 1.1 V", lambda t: 0.3, lambda t: 2.5, 1.1, 1.1),
    ]
    ok = True
    print("[3] 闭环，C 与 Python 的电流最大相差：")
    for name, ref, u_max, emf, ff in cases:
        i_py = run_loop(CurrentPi(kp, ki_ts), ref, u_max, emf, ff, 20e-3)
        i_c = run_loop(cfoc.CurrentPi(kp, ki_ts), ref, u_max, emf, ff, 20e-3)
        diff = max(abs(a - b) for a, b in zip(i_py, i_c))
        final = ref(20e-3)
        good = diff < TOL_CURRENT and abs(i_c[-1] - min(final, u_max(20e-3) / RS)) < 1e-3
        ok = ok and good
        print(f"    {name}：{diff * 1e3:.2e} mA，终值 {i_c[-1]:.4f} A  {_flag(good)}")
    return ok


def main() -> int:
    ok = all([random_beats(), rules(), closed_loop()])
    print("PI SIL 通过" if ok else "PI SIL 没通过")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
