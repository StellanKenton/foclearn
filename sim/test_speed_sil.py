"""S5 步骤 ③：SIL，C 版斜坡和速度环（focspeed.c）与 Python 版（speed_loop.py）对比。

1. 斜坡：随机单步和 Python 比；再按规则检查：正好停在目标上、上限为 0、参数错误、空指针。
2. 速度环启动：斜坡从测到的转速开始，积分器清零，参数不变。
3. 速度环随机单步：输出、斜坡、积分器都和 Python 比。
4. 速度环的规则，不和 Python 比：前馈的大小、限幅、出错时什么都不变。
   两个版本犯同样的错时，第 3 项发现不了。
5. 闭环：speed_sim.py 的四个过程，由 C 版控制电机，Python 版每一步都吃同样的输入，比较 iq 命令。
   不各跑一遍再比转速：角度的读数有一格取整不同，转速就会差 1 rpm 以上，看不出是谁的错。

运行：.venv/bin/python sim/test_speed_sil.py
"""

from __future__ import annotations

import ctypes
import math
import random
import sys
from typing import List, Tuple

import cfoc
import speed_loop
import speed_sim

N_RANDOM = 10000
SEED = 20261229
RAD_S = math.tau / 60.0                 # 1 rpm 是多少 rad/s
FC = 20
MAX_STEP = 5000.0 * RAD_S * 1e-3        # 斜坡 5000 rpm/s，每步 0.5236 rad/s
TOL_SPEED = 2e-5                        # 单步允许误差 (rad/s)
TOL_IQ = 5e-6                           # 单步允许误差 (A)
EDGE = 1e-5                             # 离限幅边界这么近时跳过 (A)：float 舍入可能让两边判断不同
TOL_LOOP = 2e-5                         # 闭环里 iq 命令允许误差 (A)，包括积分器累积的舍入
BAD = (("nan", math.nan), ("inf", math.inf), ("-inf", -math.inf))


def _f32(v: float) -> float:
    return ctypes.c_float(v).value


def _flag(ok: bool) -> str:
    return "OK" if ok else "FAIL"


def _report(cases: List[Tuple[str, bool]]) -> bool:
    for name, good in cases:
        print(f"    {name}  {_flag(good)}")
    return all(good for _, good in cases)


def _loop() -> cfoc.SpeedLoop:
    kp, ki = speed_sim.GAINS[FC]
    return cfoc.SpeedLoop(kp, ki * 1e-3, speed_sim.IQ_MAX, MAX_STEP, speed_sim.ACCEL_FF / 1e-3)


def ramp_random() -> bool:
    rng = random.Random(SEED)
    worst, wrong_out, near = 0.0, 0, 0
    for _ in range(N_RANDOM):
        value, step = _f32(rng.uniform(-75.0, 75.0)), _f32(rng.uniform(0.01, 5.0))
        # 一半的目标离得很近，走一步就到
        target = _f32(value + rng.uniform(-step, step) if rng.random() < 0.5 else rng.uniform(-75.0, 75.0))
        near += abs(target - value) <= step
        py = speed_loop.SpeedRamp(step / speed_loop.TS)
        py.start(value)
        c = cfoc.Ramp(step, value)
        ret, out = c.step_raw(target)
        if ret != cfoc.FOCSPEED_OK:
            print(f"[1] 斜坡：返回 {ret}，应为 {cfoc.FOCSPEED_OK}（函数体还没写？）  FAIL")
            return False
        wrong_out += out != c.value
        worst = max(worst, abs(out - py.step(target)))
    ok = worst < TOL_SPEED and wrong_out == 0
    print(f"[1] 斜坡，{N_RANDOM} 组随机单步（{near} 组一步就到）：最多差 {worst:.1e} rad/s，"
          f"输出和 value 不同 {wrong_out} 次  {_flag(ok)}")
    return ok


def ramp_rules() -> bool:
    cases = []
    for start, target in ((0.0, 52.36), (52.36, -20.0), (-3.0, 0.1)):
        c, want = cfoc.Ramp(MAX_STEP, start), _f32(target)
        path = [c.step_raw(target)[1] for _ in range(200)]
        steps = math.ceil(abs(target - start) / MAX_STEP)
        cases.append((f"{start:g} → {target:g} rad/s：{steps} 步到，正好停住，不走过头",
                      path[steps - 2] != want and all(v == want for v in path[steps:])
                      and min(start, target) - 1e-5 <= min(path) and max(path) <= max(start, target) + 1e-5))
    c = cfoc.Ramp(0.0, 10.0)
    cases.append(("maxStep = 0：停在原处，返回成功", c.step_raw(50.0) == (cfoc.FOCSPEED_OK, 10.0)))

    def rejected(c: cfoc.Ramp, target: float) -> bool:
        ret, out = c.step_raw(target)
        return ret == cfoc.FOCSPEED_ERR_PARAM and math.isnan(out) and c.value == 10.0

    cases.append(("目标是 nan、±inf：拒绝，什么都不变",
                  all(rejected(cfoc.Ramp(MAX_STEP, 10.0), v) for _, v in BAD)))
    cases.append(("maxStep 是 −1、nan：拒绝，什么都不变",
                  all(rejected(cfoc.Ramp(v, 10.0), 50.0) for v in (-1.0, math.nan))))
    c = cfoc.Ramp(MAX_STEP, 10.0)
    good = all(c.start_raw(v) == cfoc.FOCSPEED_ERR_PARAM and c.value == 10.0 for _, v in BAD)
    cases.append(("focRampStart：起点是 nan、±inf 时拒绝，正常时设好起点",
                  good and c.start_raw(-31.5) == cfoc.FOCSPEED_OK and c.value == -31.5
                  and c.ramp.maxStep == _f32(MAX_STEP)))
    nulls = cfoc.speed_null_returns()
    cases.append((f"六个空指针：返回 {nulls}", all(ret == cfoc.FOCSPEED_ERR_NULL for ret in nulls)))
    return _report(cases)


def speed_start() -> bool:
    print("[2] 速度环启动")
    c = _loop()
    before = bytes(c.speed)[8:16] + bytes(c.speed)[20:]     # kp、kiTs、accelGain、iqMax
    c.state = (0.0, -0.08)
    cases = []
    good = c.start_raw(31.4) == cfoc.FOCSPEED_OK
    cases.append(("斜坡从测到的转速开始，积分器清零", good and c.state == (_f32(31.4), 0.0)))
    cases.append(("PI 参数、前馈、上限、maxStep 不变",
                  bytes(c.speed)[8:16] + bytes(c.speed)[20:] == before and c.speed.ramp.maxStep == _f32(MAX_STEP)))
    c.state = (5.0, 0.03)
    kept = all(c.start_raw(v) == cfoc.FOCSPEED_ERR_PARAM and c.state == (5.0, _f32(0.03)) for _, v in BAD)
    cases.append(("转速是 nan、±inf：拒绝，斜坡和积分器都不变", kept))
    return _report(cases)


def speed_random() -> bool:
    rng = random.Random(SEED + 1)
    kp, ki = speed_sim.GAINS[FC]
    worst = [0.0, 0.0, 0.0]
    saturated = skipped = 0
    for _ in range(N_RANDOM):
        value, integral = _f32(rng.uniform(-75.0, 75.0)), _f32(rng.uniform(-0.1, 0.1))
        target = _f32(value + rng.uniform(-1.0, 1.0) if rng.random() < 0.3 else rng.uniform(-75.0, 75.0))
        meas = _f32(value + rng.uniform(-8.0, 8.0))
        py = speed_loop.SpeedController(kp, ki, speed_sim.IQ_MAX, 5000.0, accel_ff=speed_sim.ACCEL_FF)
        py.ramp.value, py.pi.integral = value / RAD_S, integral
        c = _loop()
        c.state = (value, integral)
        want = py.step(target / RAD_S, meas / RAD_S)
        ret, out = c.step_raw(target, meas)
        if ret != cfoc.FOCSPEED_OK:
            print(f"[3] 速度环：返回 {ret}，应为 {cfoc.FOCSPEED_OK}（函数体还没写？）  FAIL")
            return False
        ref = py.ramp.value * RAD_S
        total = kp * (ref - meas) + integral + (ref - value) / 1e-3 * speed_sim.ACCEL_FF
        if abs(abs(total) - speed_sim.IQ_MAX) < EDGE:
            skipped += 1
            continue
        saturated += abs(total) > speed_sim.IQ_MAX
        for k, error in enumerate((out - want, c.state[0] - ref, c.state[1] - py.pi.integral)):
            worst[k] = math.inf if math.isnan(error) else max(worst[k], abs(error))
    ok = worst[0] < TOL_IQ and worst[1] < TOL_SPEED and worst[2] < TOL_IQ
    print(f"[3] 速度环，{N_RANDOM} 组随机单步（饱和 {saturated} 组，跳过 {skipped} 组），最大误差：")
    print(f"    iq {worst[0]:.1e} A，斜坡 {worst[1]:.1e} rad/s，积分器 {worst[2]:.1e} A  {_flag(ok)}")
    return ok


def speed_rules() -> bool:
    print("[4] 速度环的规则")
    cases = []
    c = _loop()
    c.speed.pi.kp = c.speed.pi.kiTs = 0.0                   # 只剩前馈
    path = [c.step_raw(52.36, 0.0)[1] for _ in range(120)]
    cases.append((f"只留前馈，斜坡 5000 rpm/s：{path[50] * 1e3:.1f} mA（应为 49.0），走完后 {path[110] * 1e3:.1f} mA",
                  abs(path[50] - 0.0490) < 1e-4 and path[110] == 0.0))
    path = [c.step_raw(-52.36, 0.0)[1] for _ in range(50)]
    cases.append((f"反方向：{path[30] * 1e3:.1f} mA（应为 −49.0）", abs(path[30] + 0.0490) < 1e-4))
    c = _loop()
    outs = [c.step_raw(70.0, 0.0)[1] for _ in range(300)]
    cases.append(("转子卡住：iq 停在 100 mA，积分器不再涨",
                  max(outs) == _f32(speed_sim.IQ_MAX) and c.state[1] < speed_sim.IQ_MAX + 0.01))

    def unchanged(target: float, meas: float, iq_max: float = speed_sim.IQ_MAX,
                  max_step: float = MAX_STEP) -> bool:
        c = _loop()
        c.speed.iqMax, c.speed.ramp.maxStep = iq_max, max_step
        c.state = (10.0, 0.03)
        ret, out = c.step_raw(target, meas)
        return ret == cfoc.FOCSPEED_ERR_PARAM and math.isnan(out) and c.state == (10.0, _f32(0.03))

    c = _loop()
    c.state = (10.0, 0.03)
    cases.append(("iqRef 是空指针：返回 -1，斜坡和积分器不变",
                  c.step_without_out(20.0, 10.0) == cfoc.FOCSPEED_ERR_NULL and c.state == (10.0, _f32(0.03))))
    note = "拒绝，斜坡、积分器、输出都不变"
    cases.append((f"目标是 nan、±inf：{note}", all(unchanged(v, 10.0) for _, v in BAD)))
    cases.append((f"测到的转速是 nan、±inf：{note}", all(unchanged(20.0, v) for _, v in BAD)))
    cases.append((f"iqMax 是 −0.1、nan：{note}", all(unchanged(20.0, 10.0, iq_max=v) for v in (-0.1, math.nan))))
    cases.append((f"maxStep 是 −1、nan：{note}", all(unchanged(20.0, 10.0, max_step=v) for v in (-1.0, math.nan))))
    return _report(cases)


class Both:
    """C 版控制电机，Python 版在旁边吃同样的输入。"""

    worst = 0.0                         # iq 命令最多差多少 (A)

    def __init__(self, *args) -> None:
        self.c, self.py = cfoc.SpeedController(*args), speed_loop.SpeedController(*args)
        self.pi, self.ramp = self.c.pi, self.c.ramp

    def start(self, measured_rpm: float) -> None:
        self.py.pi.integral = self.pi.integral
        self.c.start(measured_rpm)
        self.py.start(measured_rpm)

    def step(self, target_rpm: float, measured_rpm: float) -> float:
        out = self.c.step(target_rpm, measured_rpm)
        error = abs(out - self.py.step(target_rpm, measured_rpm))
        Both.worst = math.inf if math.isnan(error) else max(Both.worst, error)
        return out


def closed_loop() -> bool:
    print("[5] 闭环，C 与 Python 的 iq 命令最多相差：")
    ff = dict(accel=5000.0, accel_ff=speed_sim.ACCEL_FF)
    runs = (("0 → 500 rpm，斜坡和前馈", dict(target=lambda t: 500.0, duration=0.4, **ff)),
            ("0 → 500 rpm，不用斜坡", dict(target=lambda t: 500.0, duration=0.3)),
            ("500 → −500 rpm，斜坡和前馈", dict(target=lambda t: -500.0, duration=0.5, rpm0=500.0, **ff)),
            ("在 300 rpm 时启动", dict(target=lambda t: 300.0, duration=0.3, rpm0=300.0, leftover=-0.08, **ff)))
    ok = True
    for name, kw in runs:
        Both.worst = 0.0
        try:
            tr = speed_sim.simulate(fc=FC, controller=Both, **kw)
        except ValueError as exc:
            print(f"    {name}：{exc}  FAIL")
            return False
        end = float(tr.rpm[-2000:].mean())
        good = Both.worst < TOL_LOOP and abs(end - kw["target"](1.0)) < 5.0
        ok = ok and good
        print(f"    {name}：{Both.worst * 1e3:.1e} mA，最后平均 {end:.0f} rpm  {_flag(good)}")
    return ok


def main() -> int:
    ok = all([ramp_random(), ramp_rules(), speed_start(), speed_random(), speed_rules(), closed_loop()])
    print("速度环 SIL 通过" if ok else "速度环 SIL 没通过")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
