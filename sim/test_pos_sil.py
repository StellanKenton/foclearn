"""S5 步骤 ⑦：SIL，C 版梯形规划和位置环（focpos.c）与 Python 版（pos_loop.py）对比。

1. 规划器：随机单步和 Python 比。
2. 规划器的规则，不和 Python 比：正好停住、不冲过头、参数错误、空指针。
3. 位置环启动：规划和速度环从测到的值开始，积分器清零，参数不变。
4. 位置环随机单步：iq、规划、速度环的斜坡和积分器都和 Python 比。
5. 位置环的规则：方向，出错时什么都不变（规划也不能变）。
6. 闭环：pos_sim.py 的五个过程，由 C 版控制电机，Python 版每一步都吃同样的输入，比较 iq 命令。

C 版的单位是 rad 和 rad/s，Python 版是度和 rpm。

运行：.venv/bin/python sim/test_pos_sil.py
"""

from __future__ import annotations

import ctypes
import math
import random
import sys
from typing import List, Tuple

import cfoc
import pos_loop
import pos_sim
import speed_loop
import speed_sim

N_RANDOM = 10000
SEED = 20261229
RAD_S = math.tau / 60.0                 # 1 rpm 是多少 rad/s
FC, FP = 20, 5.0
K_POS = math.tau * FP
MAX_SPEED = pos_sim.V_MAX * RAD_S
MAX_STEP = pos_sim.ACCEL * RAD_S * 1e-3         # 规划每步 0.5236 rad/s
RAMP_STEP = pos_sim.SPEED_RAMP * RAD_S * 1e-3   # 速度环自己的斜坡，每步 5.236 rad/s
MAX_COMMAND = pos_sim.MAX_COMMAND * RAD_S       # 速度命令的上限，41.89 rad/s
TOL_POS = 2e-6                          # 单步允许误差 (rad)
TOL_SPEED = 1e-4                        # 单步允许误差 (rad/s)
TOL_IQ = 2e-5                           # 单步允许误差 (A)
EDGE = 2e-5                             # 离限幅边界这么近时跳过 (A)
TOL_LOOP = 2e-4                         # 闭环里 iq 命令允许误差 (A)
BAD = (math.nan, math.inf, -math.inf)


def _f32(v: float) -> float:
    return ctypes.c_float(v).value


def _flag(ok: bool) -> str:
    return "OK" if ok else "FAIL"


def _report(cases: List[Tuple[str, bool]]) -> bool:
    for name, good in cases:
        print(f"    {name}  {_flag(good)}")
    return all(good for _, good in cases)


def _planner() -> cfoc.Planner:
    return cfoc.Planner(MAX_SPEED, MAX_STEP)


def _speed() -> cfoc.SpeedLoop:
    kp, ki = speed_sim.GAINS[FC]
    return cfoc.SpeedLoop(kp, ki * 1e-3, speed_sim.IQ_MAX, RAMP_STEP, speed_sim.ACCEL_FF / 1e-3)


def _loop() -> cfoc.PosLoop:
    return cfoc.PosLoop(K_POS, _planner(), _speed(), MAX_COMMAND)


def _python() -> pos_loop.PositionController:
    kp, ki = speed_sim.GAINS[FC]
    speed = speed_loop.SpeedController(kp, ki, speed_sim.IQ_MAX, pos_sim.SPEED_RAMP, accel_ff=speed_sim.ACCEL_FF)
    return pos_loop.PositionController(K_POS, pos_loop.TrapezoidPlanner(pos_sim.V_MAX, pos_sim.ACCEL), speed,
                                       pos_sim.MAX_COMMAND)


def _distance(rng: random.Random) -> float:
    """目标离规划的角度多远 (rad)：近的、中等的、远的各占一部分。"""
    return rng.choice((1e-3, 0.1, 2.0, 30.0)) * rng.uniform(-1.0, 1.0)


def planner_random() -> bool:
    rng = random.Random(SEED)
    worst, last = [0.0, 0.0], 0
    for _ in range(N_RANDOM):
        position, velocity = _f32(rng.uniform(-6.0, 6.0)), _f32(rng.uniform(-MAX_SPEED, MAX_SPEED))
        if rng.random() < 0.3:
            velocity = _f32(rng.uniform(-MAX_STEP, MAX_STEP))
        target = _f32(position + _distance(rng))
        py = pos_loop.TrapezoidPlanner(pos_sim.V_MAX, pos_sim.ACCEL)
        py.start(math.degrees(position), velocity / RAD_S)
        py.step(math.degrees(target))
        c = _planner()
        c.state = (position, velocity)
        ret = c.step_raw(target)
        if ret != cfoc.FOCPOS_OK:
            print(f"[1] 规划器：返回 {ret}，应为 {cfoc.FOCPOS_OK}（函数体还没写？）  FAIL")
            return False
        last += c.state[0] == target
        for k, error in enumerate((c.state[0] - math.radians(py.position), c.state[1] - py.velocity * RAD_S)):
            worst[k] = math.inf if math.isnan(error) else max(worst[k], abs(error))
    ok = worst[0] < TOL_POS and worst[1] < TOL_SPEED
    print(f"[1] 规划器，{N_RANDOM} 组随机单步（{last} 组一步就到）：角度最多差 {worst[0]:.1e} rad，"
          f"转速最多差 {worst[1]:.1e} rad/s  {_flag(ok)}")
    return ok


def planner_rules() -> bool:
    print("[2] 规划器的规则")
    cases = []
    for degrees, steps in ((90.0, 110), (-720.0, 460), (0.5, 9)):
        c, target = _planner(), _f32(math.radians(degrees))
        path = []
        for _ in range(steps + 60):
            c.step_raw(target)
            path.append(c.state)
        arrive = next((k + 1 for k in range(len(path)) if all(v == (target, 0.0) for v in path[k:])), None)
        sign = math.copysign(1.0, degrees)
        over = max((p - target) * sign for p, _ in path)
        jump = max(abs(b - a) for (_, a), (_, b) in zip([(0.0, 0.0)] + path, path))
        good = (arrive is not None and abs(arrive - steps) <= 5 and over <= 1e-5
                and jump <= MAX_STEP * 1.0001 and max(abs(v) for _, v in path) <= MAX_SPEED * 1.0001)
        cases.append((f"0 → {degrees:g}°：{arrive} 步到（应约 {steps}），正好停住，不冲过头", good))
    c = _planner()
    c.state = (0.0, 0.0)
    for _ in range(100):
        c.step_raw(math.tau)
    before = c.state[1]
    c.step_raw(-1.0)
    cases.append(("中途改目标：转速只变一步", math.isclose(before - c.state[1], MAX_STEP, rel_tol=1e-4)))
    # 目标改到马上要经过的地方：转速还很高，不能直接停住
    c.state = (0.0, 30.0)
    c.step_raw(1e-4)
    cases.append(("30 rad/s 时，目标改到前方 0.0001 rad：照常减速，角度走 1 ms 的路",
                  math.isclose(c.state[1], 30.0 - MAX_STEP, rel_tol=1e-5)
                  and math.isclose(c.state[0], c.state[1] * 1e-3, rel_tol=1e-4)))

    def rejected(field: str = "", value: float = 0.0, target: float = 1.0) -> bool:
        c = _planner()
        c.state = (0.5, 2.0)
        if field:
            setattr(c.planner, field, value)
        return c.step_raw(target) == cfoc.FOCPOS_ERR_PARAM and c.state == (0.5, 2.0)

    cases.append(("目标是 nan、±inf：拒绝，角度和转速不变", all(rejected(target=v) for v in BAD)))
    for field in ("maxSpeed", "maxStep", "period"):
        cases.append((f"{field} 是 0、−1、nan：拒绝，角度和转速不变",
                      all(rejected(field, v) for v in (0.0, -1.0, math.nan))))
    c = _planner()
    c.state = (0.5, 2.0)
    good = all(c.start_raw(v, 1.0) == cfoc.FOCPOS_ERR_PARAM and c.start_raw(1.0, v) == cfoc.FOCPOS_ERR_PARAM
               and c.state == (0.5, 2.0) for v in BAD)
    limits = bytes(c.planner)[8:]
    cases.append(("focPlannerStart：nan、±inf 时拒绝，正常时设好起点，其他参数不变",
                  good and c.start_raw(-31.5, 4.0) == cfoc.FOCPOS_OK and c.state == (-31.5, 4.0)
                  and bytes(c.planner)[8:] == limits))
    nulls = cfoc.pos_null_returns()
    cases.append((f"五个空指针：返回 {nulls}", all(ret == cfoc.FOCPOS_ERR_NULL for ret in nulls)))
    return _report(cases)


def _parameters(c: cfoc.PosLoop) -> Tuple[float, ...]:
    p, s = c.pos.planner, c.pos.speed
    return (p.maxSpeed, p.maxStep, p.period, s.ramp.maxStep, s.pi.kp, s.pi.kiTs, s.accelGain, s.iqMax, c.pos.kPos,
            c.pos.maxCommand)


def pos_start() -> bool:
    print("[3] 位置环启动")
    c = _loop()
    before = _parameters(c)
    c.state = (1.0, 2.0, 3.0, -0.08)
    good = c.start_raw(7.0, 15.7) == cfoc.FOCPOS_OK
    cases = [("规划从测到的角度和转速开始，斜坡从测到的转速开始，积分器清零",
              good and c.state == (7.0, _f32(15.7), _f32(15.7), 0.0)),
             ("所有参数不变", _parameters(c) == before)]
    old = (1.0, 2.0, 3.0, _f32(0.03))
    c.state = old
    kept = all(c.start_raw(a, b) == cfoc.FOCPOS_ERR_PARAM and c.state == old
               for v in BAD for a, b in ((v, 1.0), (1.0, v)))
    cases.append(("角度或转速是 nan、±inf：拒绝，规划和速度环都不变", kept))
    return _report(cases)


def pos_random() -> bool:
    rng = random.Random(SEED + 1)
    kp, _ = speed_sim.GAINS[FC]
    worst = [0.0] * 5
    saturated = skipped = limited = 0
    for _ in range(N_RANDOM):
        position, velocity = _f32(rng.uniform(-6.0, 6.0)), _f32(rng.uniform(-MAX_SPEED, MAX_SPEED))
        ramp, integral = _f32(velocity + rng.uniform(-4.0, 4.0)), _f32(rng.uniform(-0.1, 0.1))
        target = _f32(position + _distance(rng))
        meas_pos, meas_speed = _f32(position + rng.uniform(-0.15, 0.15)), _f32(velocity + rng.uniform(-6.0, 6.0))
        if rng.random() < 0.2:          # 落后或超前很多，命令要被限制；斜坡离上限不到一步，看得出限在哪里
            sign = rng.choice((-1.0, 1.0))
            ramp = _f32(sign * (MAX_COMMAND + rng.uniform(-5.0, 5.0)))
            meas_pos, meas_speed = _f32(position - sign * rng.uniform(4.0, 30.0)), _f32(ramp + rng.uniform(-6.0, 6.0))
            limited += 1
        py = _python()
        py.planner.start(math.degrees(position), velocity / RAD_S)
        py.speed.ramp.value, py.speed.pi.integral = ramp / RAD_S, integral
        want = py.step(math.degrees(target), math.degrees(meas_pos), meas_speed / RAD_S)
        c = _loop()
        c.state = (position, velocity, ramp, integral)
        ret, out = c.step_raw(target, meas_pos, meas_speed)
        if ret != cfoc.FOCPOS_OK:
            print(f"[4] 位置环：返回 {ret}，应为 {cfoc.FOCPOS_OK}（函数体还没写？）  FAIL")
            return False
        ref = py.speed.ramp.value * RAD_S
        total = kp * (ref - meas_speed) + integral + (ref - ramp) / 1e-3 * speed_sim.ACCEL_FF
        if abs(abs(total) - speed_sim.IQ_MAX) < EDGE:
            skipped += 1
            continue
        saturated += abs(total) > speed_sim.IQ_MAX
        expected = (want, math.radians(py.planner.position), py.planner.velocity * RAD_S, ref, py.speed.pi.integral)
        for k, (got, value) in enumerate(zip((out, *c.state), expected)):
            error = abs(got - value)
            worst[k] = math.inf if math.isnan(error) else max(worst[k], error)
    ok = all(w < t for w, t in zip(worst, (TOL_IQ, TOL_POS, TOL_SPEED, TOL_SPEED, TOL_IQ)))
    print(f"[4] 位置环，{N_RANDOM} 组随机单步（iq 饱和 {saturated} 组，速度命令到上限 {limited} 组，跳过 {skipped} 组），最大误差：")
    print(f"    iq {worst[0]:.1e} A，规划 {worst[1]:.1e} rad 和 {worst[2]:.1e} rad/s，"
          f"斜坡 {worst[3]:.1e} rad/s，积分器 {worst[4]:.1e} A  {_flag(ok)}")
    return ok


def pos_rules() -> bool:
    print("[5] 位置环的规则")
    cases = []
    for behind in (0.05, -0.05):
        c = _loop()
        c.start_raw(7.0, 0.0)
        ret, out = c.step_raw(7.0, 7.0 - behind, 0.0)
        cases.append((f"转子{'落后' if behind > 0 else '超前'} 0.05 rad：速度命令 {c.state[2]:.3f} rad/s"
                      f"（应为 {K_POS * behind:.3f}），iq {'为正' if behind > 0 else '为负'}",
                      ret == cfoc.FOCPOS_OK and math.isclose(c.state[2], K_POS * behind, rel_tol=1e-4)
                      and out * behind > 0.0))
    for behind in (12.0, -12.0):
        c, near = _loop(), math.copysign(MAX_COMMAND - 1.0, behind)
        c.state = (7.0, math.copysign(MAX_SPEED, behind), near, 0.0)
        ret, _ = c.step_raw(7.0 + 5.0 * behind, 7.0 - behind, near)
        cases.append((f"规划走在{'正' if behind > 0 else '反'}方向最高速，转子落后 12 rad：速度命令 {c.state[2]:.2f} rad/s"
                      f"（应为 {math.copysign(MAX_COMMAND, behind):.2f}）",
                      ret == cfoc.FOCPOS_OK and math.isclose(c.state[2], math.copysign(MAX_COMMAND, behind), rel_tol=1e-5)))
    old = (1.0, 2.0, 3.0, _f32(0.03))

    def unchanged(target: float = 5.0, meas_pos: float = 1.0, meas_speed: float = 2.0, change=None) -> bool:
        c = _loop()
        if change is not None:
            change(c.pos)
        c.state = old
        ret, out = c.step_raw(target, meas_pos, meas_speed)
        return ret == cfoc.FOCPOS_ERR_PARAM and math.isnan(out) and c.state == old

    def setter(path: str, value: float):
        def change(pos) -> None:
            *parents, name = path.split(".")
            for parent in parents:
                pos = getattr(pos, parent)
            setattr(pos, name, value)
        return change

    note = "拒绝，规划、斜坡、积分器、输出都不变"
    cases.append((f"目标是 nan、±inf：{note}", all(unchanged(target=v) for v in BAD)))
    cases.append((f"测到的角度是 nan、±inf：{note}", all(unchanged(meas_pos=v) for v in BAD)))
    cases.append((f"测到的转速是 nan、±inf：{note}", all(unchanged(meas_speed=v) for v in BAD)))
    for path, values in (("kPos", (-1.0, math.nan, math.inf)), ("maxCommand", (0.0, -1.0, math.nan, math.inf)),
                         ("planner.maxStep", (0.0, math.nan)),
                         ("speed.iqMax", (-0.1, math.nan)), ("speed.ramp.maxStep", (-1.0, math.nan))):
        text = "、".join(f"{v:g}" for v in values)
        cases.append((f"{path} 是 {text}：{note}", all(unchanged(change=setter(path, v)) for v in values)))
    c = _loop()
    c.state = old
    cases.append(("iqRef 是空指针：返回 -1，什么都不变",
                  c.step_without_out(5.0, 1.0, 2.0) == cfoc.FOCPOS_ERR_NULL and c.state == old))
    return _report(cases)


class Both:
    """C 版控制电机，Python 版在旁边吃同样的输入。参数从 Python 版的对象里取。"""

    worst = 0.0                         # iq 命令最多差多少 (A)

    class _Plan:
        """把 C 版的规划换算成度和 rpm，给 simulate() 画图用。"""

        def __init__(self, pos) -> None:
            self.pos = pos

        @property
        def position(self) -> float:
            return math.degrees(self.pos.planner.position)

        @property
        def velocity(self) -> float:
            return self.pos.planner.velocity / RAD_S

    def __init__(self, k_pos: float, planner, speed, max_command_rpm: float) -> None:
        self.py = pos_loop.PositionController(k_pos, planner, speed, max_command_rpm)
        self.c = cfoc.PosLoop(k_pos, cfoc.Planner(planner.v_max_rpm * RAD_S, planner.accel_rpm_s * RAD_S * 1e-3),
                              _speed(), max_command_rpm * RAD_S)
        self.planner = Both._Plan(self.c.pos)

    def start(self, measured_deg: float, measured_rpm: float) -> None:
        self.c.pos.speed.pi.integral = self.py.speed.pi.integral
        ret = self.c.start_raw(math.radians(measured_deg), measured_rpm * RAD_S)
        if ret != cfoc.FOCPOS_OK:
            raise ValueError(f"focPosStart 返回 {ret}")
        self.py.start(measured_deg, measured_rpm)

    def step(self, target_deg: float, measured_deg: float, measured_rpm: float) -> float:
        ret, out = self.c.step_raw(math.radians(target_deg), math.radians(measured_deg), measured_rpm * RAD_S)
        if ret != cfoc.FOCPOS_OK:
            raise ValueError(f"focPosStep 返回 {ret}")
        error = abs(out - self.py.step(target_deg, measured_deg, measured_rpm))
        Both.worst = math.inf if math.isnan(error) else max(Both.worst, error)
        return out


def closed_loop() -> bool:
    print("[6] 闭环，C 与 Python 的 iq 命令最多相差：")
    push = lambda t: pos_sim.PUSH_TORQUE if pos_sim.PUSH_START <= t < pos_sim.PUSH_END else 0.0
    runs = (("0 → 90°", 90.0, dict(target=lambda t: 90.0, duration=0.6)),
            ("停住时推开再松手", 0.0, dict(target=lambda t: 0.0, duration=0.8, push=push)),
            ("中途从 360° 改成 −45°", -45.0, dict(target=lambda t: 360.0 if t < 0.1 else -45.0, duration=0.8)),
            ("在 150 rpm 时启动", 0.0, dict(target=lambda t: 0.0, duration=0.5, rpm0=150.0)),
            ("按住 0.6 s 再松手，目标 720°", 720.0,
             dict(target=lambda t: 720.0, duration=1.2, held=lambda t: t < pos_sim.HELD_UNTIL)))
    ok = True
    for name, end, kw in runs:
        Both.worst = 0.0
        try:
            tr = pos_sim.simulate(fp=FP, fc=FC, controller=Both, **kw)
        except ValueError as exc:
            print(f"    {name}：{exc}  FAIL")
            return False
        error = abs(float(tr.seen[-400:].mean()) - end)
        good = Both.worst < TOL_LOOP and error < 0.6
        ok = ok and good
        print(f"    {name}：{Both.worst * 1e3:.1e} mA，最后误差 {error:.2f}°  {_flag(good)}")
    return ok


def main() -> int:
    ok = all([planner_random(), planner_rules(), pos_start(), pos_random(), pos_rules(), closed_loop()])
    print("位置环 SIL 通过" if ok else "位置环 SIL 没通过")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
