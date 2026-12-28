"""S4 步骤 ①、③：SIL，C 版电流 PI（focpi.c）与 Python 版（current_pi.py）对比。

1. 随机单拍：10000 组随机的积分器、给定、测量、前馈、上限，比较输出和新的积分器。
2. 规则：不和 Python 比，直接检查限幅、抗饱和、上限为 0、参数错误时的行为。
   两个版本犯同样的错时，第 1 项发现不了。
3. 闭环：同一个电机模型，两个版本各跑一遍，电流曲线最大相差 < 0.01 mA。
4. d、q 双轴（步骤 ③）：focPiDqStep 没有 Python 版，只检查规则：d 轴优先，q 轴用剩下的，
   电压矢量不超过上限；失败时积分器和输出都不变。单轴的 focPiStep 要先通过前 3 项。
5. 前馈（步骤 ⑤）：不写出公式，用电机模型检查。给电机加上“R × i + 前馈”，前馈正确时
   正好抵消转速的影响，电流应该一点都不变。
6. 角度提前（步骤 ⑤）：让一个匀速转子走一小段时间，输出要和它到达的位置重合，并且在 [0, 2π) 里。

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
PSI_F = 0.0035          # 磁链 (Wb)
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


def dq_random() -> bool:
    """随机单拍，用单轴 focPiStep 做参照。float 只有约 7 位有效数字，长度允许误差 TOL_BEAT。"""
    rng = random.Random(SEED + 1)
    kp, ki_ts = gains(FC)
    pair, axis = cfoc.CurrentPiDq(kp, ki_ts), cfoc.CurrentPi(kp, ki_ts)
    count = {"d 用满": 0, "q 被限": 0, "都没限": 0}
    bad = {"返回值": 0, "长度超限": 0, "d 轴": 0, "q 轴": 0, "q 没用满剩余": 0, "积分器": 0}

    for _ in range(N_RANDOM):
        ints, ref, meas, ff = ([_f32(rng.uniform(-a, a)) for _ in range(2)]
                               for a in (3.0, 0.5, 0.5, 2.0))
        u_max = _f32(rng.uniform(0.0, 6.9))
        want, want_int = [], []
        for k, top in ((0, u_max), (1, 1e6)):       # q 轴先按不限幅算
            axis.integral = ints[k]
            want.append(axis.step(ref[k], meas[k], top, ff[k]))
            want_int.append(axis.integral)
        length = math.hypot(*want)
        if abs(length - u_max) < EDGE and abs(want[0]) < u_max:
            continue
        pair.integral = tuple(ints)
        ret, (ud, uq) = pair.step_raw(tuple(ref), tuple(meas), u_max, tuple(ff))
        if ret != cfoc.FOCPI_OK or math.isnan(ud) or math.isnan(uq):
            bad["返回值"] += 1
            continue
        got_int = pair.integral
        bad["长度超限"] += math.hypot(ud, uq) > u_max + TOL_BEAT
        bad["d 轴"] += abs(ud - want[0]) > TOL_BEAT or abs(got_int[0] - want_int[0]) > TOL_BEAT
        if length < u_max:
            count["都没限"] += 1
            bad["q 轴"] += abs(uq - want[1]) > TOL_BEAT
            bad["积分器"] += abs(got_int[1] - want_int[1]) > TOL_BEAT
            continue
        count["d 用满" if abs(want[0]) >= u_max else "q 被限"] += 1
        bad["q 没用满剩余"] += abs(ud * ud + uq * uq - u_max * u_max) > TOL_BEAT * 10 or uq * want[1] < 0
        outward = (ref[1] - meas[1]) * want[1] > 0      # 误差让电压更超限时不许积分
        expect = ints[1] if outward else want_int[1]
        bad["积分器"] += abs(got_int[1] - expect) > TOL_BEAT

    ok = not any(bad.values()) and min(count.values()) > 100
    print(f"[4] d、q 双轴随机单拍（{'，'.join(f'{k} {v} 组' for k, v in count.items())}）：")
    print(f"    不合格：{'，'.join(f'{k} {v}' for k, v in bad.items())}  {_flag(ok)}")
    return ok


def dq_rules() -> bool:
    kp, ki_ts = gains(FC)
    ok = True
    for name, u_max in (("上限 −1 V", -1.0), ("上限 nan", math.nan)):
        pair = cfoc.CurrentPiDq(kp, ki_ts)
        pair.integral = (0.5, -0.5)
        ret, out = pair.step_raw((0.1, 0.1), (0.0, 0.0), u_max)
        good = (ret == cfoc.FOCPI_ERR_PARAM and pair.integral == (0.5, -0.5)
                and all(math.isnan(v) for v in out))
        ok = ok and good
        print(f"    {name}：返回 {ret}，两个积分器和输出不变  {_flag(good)}")

    nulls = cfoc.pi_dq_null_returns()
    good = all(ret == cfoc.FOCPI_ERR_NULL for ret in nulls)
    ok = ok and good
    print(f"    空指针：返回 {nulls}  {_flag(good)}")
    return ok


def feed_forward() -> bool:
    """前馈正确时，电流的变化率为 0；残差 L × di/dt 就是前馈错了多少伏。"""
    rng = random.Random(SEED + 2)
    worst = [0.0, 0.0]
    for _ in range(N_RANDOM):
        omega, i_d, i_q = (_f32(rng.uniform(-a, a)) for a in (700.0, 0.5, 0.5))
        ret, (ud, uq) = cfoc.feed_forward_raw(omega, (i_d, i_q), LS, PSI_F)
        if ret != cfoc.FOCPI_OK:
            print(f"[5] 前馈：返回 {ret}，应为 {cfoc.FOCPI_OK}  FAIL")
            return False
        motor = Pmsm(7, RS, LS, LS, PSI_F, 1.0)
        motor.reset(i_d, i_q, omega / 7)
        new_d, new_q = motor.step(RS * i_d + ud, RS * i_q + uq, DT)[:2]
        for k, change in enumerate((new_d - i_d, new_q - i_q)):
            error = abs(change / DT * LS)
            worst[k] = error if math.isnan(error) else max(worst[k], error)
    good = [value < TOL_BEAT for value in worst]
    print(f"[5] 前馈，{N_RANDOM} 组随机转速和电流（正反转都有），没抵消掉的电压："
          f"d 轴 {worst[0]:.1e} V  {_flag(good[0])}，q 轴 {worst[1]:.1e} V  {_flag(good[1])}")

    nulls, kept = cfoc.feed_forward_null_returns()
    null_ok = all(ret == cfoc.FOCPI_ERR_NULL for ret in nulls) and kept
    print(f"    空指针：返回 {nulls}，输出不变  {_flag(null_ok)}")
    return all(good) and null_ok


def lead_angle() -> bool:
    """输出角度和转子真正到达的位置比，按转一圈算差值；另查范围、零速和空指针。"""
    rng = random.Random(SEED + 3)
    turn = 2.0 * math.pi
    edges = [(0.0, -1e-4, 50e-6), (0.0, -628.0, 50e-6), (6.28, 628.0, 50e-6), (0.0, 0.0, 50e-6)]
    cases = edges + [(rng.uniform(0.0, 6.283), rng.uniform(-6000.0, 6000.0), rng.uniform(0.0, 1e-3))
                     for _ in range(N_RANDOM)]
    worst, in_range = 0.0, True
    for case in cases:
        theta, omega, lead = (_f32(x) for x in case)
        ret, out = cfoc.lead_angle_raw(theta, omega, lead)
        if ret != 1:
            print(f"[6] 角度提前：返回 {ret}，应为 1（函数体还没写？）  FAIL")
            return False
        rotor = complex(math.cos(theta), math.sin(theta))
        for _ in range(10):
            rotor *= complex(math.cos(omega * lead / 10), math.sin(omega * lead / 10))
        miss = complex(math.cos(out), math.sin(out)) * rotor.conjugate()
        error = abs(math.atan2(miss.imag, miss.real))
        worst = error if math.isnan(error) else max(worst, error)
        in_range = in_range and 0.0 <= out < _f32(turn)
    null_ok = cfoc.lead_angle_null_return() == -1
    print(f"[6] 角度提前，{len(cases)} 组（正反转都有）：最多差 {math.degrees(worst):.1e}°  {_flag(worst < 5e-6)}，"
          f"都在 [0, 2π) 里  {_flag(in_range)}，空指针  {_flag(null_ok)}")
    return worst < 5e-6 and in_range and null_ok


def main() -> int:
    ok = all([random_beats(), rules(), closed_loop(), dq_random(), dq_rules(), feed_forward(),
              lead_angle()])
    print("PI SIL 通过" if ok else "PI SIL 没通过")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
