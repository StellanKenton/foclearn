"""SIL：用 ctypes 调用 MotorSlim App 里的 focmath.c、focpi.c、focspeed.c 和 focpos.c，
接口与 Python 版一致。

四个源文件原样用 PC 上的 gcc 编成 sim/libfoc.so（不复制、不修改）；源文件比 .so
新时自动重新编译。也可以手动编译：

    gcc -O2 -shared -fPIC -Wall -Wextra -Wdouble-promotion \\
        -I ../MotorSlim/App/User/app/motorlib \\
        ../MotorSlim/App/User/app/motorlib/focmath.c \\
        ../MotorSlim/App/User/app/motorlib/focpi.c \\
        ../MotorSlim/App/User/app/motorlib/focspeed.c \\
        ../MotorSlim/App/User/app/motorlib/focpos.c -o sim/libfoc.so -lm
"""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
from typing import Tuple

_SIM_DIR = os.path.dirname(os.path.abspath(__file__))
FOC_SRC_DIR = os.path.normpath(
    os.path.join(_SIM_DIR, "..", "..", "MotorSlim", "App", "User", "app", "motorlib")
)
FOC_SRCS = [os.path.join(FOC_SRC_DIR, name) for name in ("focmath.c", "focpi.c", "focspeed.c", "focpos.c")]
FOC_HDRS = [os.path.join(FOC_SRC_DIR, name) for name in ("focmath.h", "focpi.h", "focspeed.h", "focpos.h")]
LIB_PATH = os.path.join(_SIM_DIR, "libfoc.so")

FOCMATH_OK = 1
FOCPI_OK = 1
FOCPI_ERR_NULL = -1
FOCPI_ERR_PARAM = -2
FOCSPEED_OK = 1
FOCSPEED_ERR_NULL = -1
FOCSPEED_ERR_PARAM = -2
FOCPOS_OK = 1
FOCPOS_ERR_NULL = -1
FOCPOS_ERR_PARAM = -2


class _AlphaBeta(ctypes.Structure):
    _fields_ = [("alpha", ctypes.c_float), ("beta", ctypes.c_float)]


class _Dq(ctypes.Structure):
    _fields_ = [("d", ctypes.c_float), ("q", ctypes.c_float)]


class _Abc(ctypes.Structure):
    _fields_ = [("a", ctypes.c_float), ("b", ctypes.c_float), ("c", ctypes.c_float)]


class _Pi(ctypes.Structure):
    _fields_ = [("kp", ctypes.c_float), ("kiTs", ctypes.c_float), ("integral", ctypes.c_float)]


class _PiDq(ctypes.Structure):
    _fields_ = [("d", _Pi), ("q", _Pi)]


class _Ramp(ctypes.Structure):
    _fields_ = [("value", ctypes.c_float), ("maxStep", ctypes.c_float)]


class _Speed(ctypes.Structure):
    _fields_ = [("ramp", _Ramp), ("pi", _Pi), ("accelGain", ctypes.c_float), ("iqMax", ctypes.c_float)]


class _Planner(ctypes.Structure):
    _fields_ = [("position", ctypes.c_float), ("velocity", ctypes.c_float), ("maxSpeed", ctypes.c_float),
                ("maxStep", ctypes.c_float), ("period", ctypes.c_float)]


class _Pos(ctypes.Structure):
    _fields_ = [("planner", _Planner), ("speed", _Speed), ("kPos", ctypes.c_float), ("maxCommand", ctypes.c_float)]


def build(force: bool = False) -> str:
    """把 FOC_SRCS 编成 libfoc.so，已是最新时跳过。返回 .so 路径。"""
    src_mtime = max(os.path.getmtime(path) for path in FOC_SRCS + FOC_HDRS)
    if not force and os.path.exists(LIB_PATH) and os.path.getmtime(LIB_PATH) >= src_mtime:
        return LIB_PATH
    cmd = [
        "gcc", "-O2", "-shared", "-fPIC",
        "-Wall", "-Wextra", "-Wdouble-promotion", "-Werror",
        "-I", FOC_SRC_DIR, *FOC_SRCS, "-o", LIB_PATH, "-lm",
    ]
    subprocess.run(cmd, check=True)
    return LIB_PATH


_F = ctypes.c_float
_lib = ctypes.CDLL(build())
_lib.focMathClarke.argtypes = [_F, _F, ctypes.POINTER(_AlphaBeta)]
_lib.focMathClarke3.argtypes = [_F, _F, _F, ctypes.POINTER(_AlphaBeta)]
_lib.focMathInvClarke.argtypes = [_F, _F, ctypes.POINTER(_Abc)]
_lib.focMathPark.argtypes = [_F, _F, _F, ctypes.POINTER(_Dq)]
_lib.focMathInvPark.argtypes = [_F, _F, _F, ctypes.POINTER(_AlphaBeta)]
_lib.focMathSvpwm.argtypes = [_F, _F, _F, ctypes.POINTER(_Abc)]
_lib.focPiReset.argtypes = [ctypes.POINTER(_Pi)]
_lib.focPiStep.argtypes = [ctypes.POINTER(_Pi), _F, _F, _F, _F, ctypes.POINTER(_F)]
_DQ_P = ctypes.POINTER(_Dq)
_lib.focPiDqReset.argtypes = [ctypes.POINTER(_PiDq)]
_lib.focPiDqStep.argtypes = [ctypes.POINTER(_PiDq), _DQ_P, _DQ_P, _DQ_P, _F, _DQ_P]
_lib.focPiDqFeedForward.argtypes = [_F, _DQ_P, _F, _F, _DQ_P]
_lib.focMathLeadAngle.argtypes = [_F, _F, _F, ctypes.POINTER(_F)]
_lib.focRampStart.argtypes = [ctypes.POINTER(_Ramp), _F]
_lib.focRampStep.argtypes = [ctypes.POINTER(_Ramp), _F, ctypes.POINTER(_F)]
_lib.focSpeedStart.argtypes = [ctypes.POINTER(_Speed), _F]
_lib.focSpeedStep.argtypes = [ctypes.POINTER(_Speed), _F, _F, ctypes.POINTER(_F)]
_lib.focPlannerStart.argtypes = [ctypes.POINTER(_Planner), _F, _F]
_lib.focPlannerStep.argtypes = [ctypes.POINTER(_Planner), _F]
_lib.focPosStart.argtypes = [ctypes.POINTER(_Pos), _F, _F]
_lib.focPosStep.argtypes = [ctypes.POINTER(_Pos), _F, _F, _F, ctypes.POINTER(_F)]
for _fn in (_lib.focMathClarke, _lib.focMathClarke3, _lib.focMathInvClarke, _lib.focMathPark,
            _lib.focMathInvPark, _lib.focMathSvpwm, _lib.focPiReset, _lib.focPiStep,
            _lib.focPiDqReset, _lib.focPiDqStep, _lib.focPiDqFeedForward,
            _lib.focMathLeadAngle, _lib.focRampStart, _lib.focRampStep, _lib.focSpeedStart,
            _lib.focSpeedStep, _lib.focPlannerStart, _lib.focPlannerStep, _lib.focPosStart,
            _lib.focPosStep):
    _fn.restype = ctypes.c_int8


def _check(ret: int, name: str) -> None:
    if ret != FOCMATH_OK:
        raise ValueError(f"{name} 返回 {ret}")


def clarke(ia: float, ib: float) -> Tuple[float, float]:
    out = _AlphaBeta()
    _check(_lib.focMathClarke(ia, ib, ctypes.byref(out)), "focMathClarke")
    return out.alpha, out.beta


def clarke3(ia: float, ib: float, ic: float) -> Tuple[float, float]:
    out = _AlphaBeta()
    _check(_lib.focMathClarke3(ia, ib, ic, ctypes.byref(out)), "focMathClarke3")
    return out.alpha, out.beta


def inv_clarke(u_alpha: float, u_beta: float) -> Tuple[float, float, float]:
    out = _Abc()
    _check(_lib.focMathInvClarke(u_alpha, u_beta, ctypes.byref(out)), "focMathInvClarke")
    return out.a, out.b, out.c


def park(i_alpha: float, i_beta: float, theta: float) -> Tuple[float, float]:
    out = _Dq()
    _check(_lib.focMathPark(i_alpha, i_beta, theta, ctypes.byref(out)), "focMathPark")
    return out.d, out.q


def inv_park(ud: float, uq: float, theta: float) -> Tuple[float, float]:
    out = _AlphaBeta()
    _check(_lib.focMathInvPark(ud, uq, theta, ctypes.byref(out)), "focMathInvPark")
    return out.alpha, out.beta


def svpwm(u_alpha: float, u_beta: float, vdc: float) -> Tuple[float, float, float]:
    out = _Abc()
    _check(_lib.focMathSvpwm(u_alpha, u_beta, vdc, ctypes.byref(out)), "focMathSvpwm")
    return out.a, out.b, out.c


class CurrentPi:
    """focpi.c 的单轴 PI，接口与 current_pi.CurrentPi 一致。C 版的抗饱和不能关。"""

    def __init__(self, kp: float, ki_ts: float) -> None:
        self.pi = _Pi(kp, ki_ts, 0.0)

    @property
    def integral(self) -> float:
        return self.pi.integral

    @integral.setter
    def integral(self, value: float) -> None:
        self.pi.integral = value

    def reset(self) -> None:
        _check(_lib.focPiReset(ctypes.byref(self.pi)), "focPiReset")

    def step_raw(self, ref: float, meas: float, u_max: float,
                 feed_forward: float = 0.0) -> Tuple[int, float]:
        """返回 (状态码, 输出)。失败时输出应保持 nan 不变。"""
        out = _F(float("nan"))
        ret = _lib.focPiStep(ctypes.byref(self.pi), ref, meas, feed_forward, u_max,
                             ctypes.byref(out))
        return ret, out.value

    def step(self, ref: float, meas: float, u_max: float, feed_forward: float = 0.0) -> float:
        ret, out = self.step_raw(ref, meas, u_max, feed_forward)
        _check(ret, "focPiStep")
        return out


def pi_null_returns() -> Tuple[int, int, int]:
    """空指针时的返回值：focPiReset(NULL)、focPiStep(NULL, ...)、out = NULL。"""
    out = _F(0.0)
    pi = _Pi(1.0, 1.0, 0.0)
    return (_lib.focPiReset(None),
            _lib.focPiStep(None, 0.0, 0.0, 0.0, 1.0, ctypes.byref(out)),
            _lib.focPiStep(ctypes.byref(pi), 0.0, 0.0, 0.0, 1.0, None))


class CurrentPiDq:
    """focpi.c 的 d、q 双轴 PI，两轴共用一个电压矢量上限。"""

    def __init__(self, kp: float, ki_ts: float) -> None:
        self.pi = _PiDq(_Pi(kp, ki_ts, 0.0), _Pi(kp, ki_ts, 0.0))

    @property
    def integral(self) -> Tuple[float, float]:
        return self.pi.d.integral, self.pi.q.integral

    @integral.setter
    def integral(self, value: Tuple[float, float]) -> None:
        self.pi.d.integral, self.pi.q.integral = value

    def reset(self) -> None:
        _check(_lib.focPiDqReset(ctypes.byref(self.pi)), "focPiDqReset")

    def step_raw(self, ref: Tuple[float, float], meas: Tuple[float, float], u_max: float,
                 feed_forward: Tuple[float, float] = (0.0, 0.0)
                 ) -> Tuple[int, Tuple[float, float]]:
        """返回 (状态码, (ud, uq))。失败时输出应保持 nan 不变。"""
        out = _Dq(float("nan"), float("nan"))
        ret = _lib.focPiDqStep(ctypes.byref(self.pi), _Dq(*ref), _Dq(*meas), _Dq(*feed_forward),
                               u_max, ctypes.byref(out))
        return ret, (out.d, out.q)


def pi_dq_null_returns() -> Tuple[int, ...]:
    """focPiDqReset(NULL)，以及 focPiDqStep 五个指针依次为空时的返回值。"""
    rets = [_lib.focPiDqReset(None)]
    for index in (0, 1, 2, 3, 5):
        args = [ctypes.byref(_PiDq()), ctypes.byref(_Dq()), ctypes.byref(_Dq()),
                ctypes.byref(_Dq()), 1.0, ctypes.byref(_Dq())]
        args[index] = None
        rets.append(_lib.focPiDqStep(*args))
    return tuple(rets)


def feed_forward_raw(omega_e: float, current: Tuple[float, float], ls: float,
                     flux: float) -> Tuple[int, Tuple[float, float]]:
    """focPiDqFeedForward：返回 (状态码, (ud, uq))。失败时输出应保持 nan 不变。"""
    out = _Dq(float("nan"), float("nan"))
    ret = _lib.focPiDqFeedForward(omega_e, _Dq(*current), ls, flux, ctypes.byref(out))
    return ret, (out.d, out.q)


def feed_forward_null_returns() -> Tuple[Tuple[int, int], bool]:
    """current、out 依次为空时的返回值，以及 current 为空时输出是否没变。"""
    out = _Dq(float("nan"), float("nan"))
    rets = (_lib.focPiDqFeedForward(1.0, None, 1.0, 1.0, ctypes.byref(out)),
            _lib.focPiDqFeedForward(1.0, _Dq(0.0, 0.0), 1.0, 1.0, None))
    return rets, out.d != out.d and out.q != out.q


def lead_angle_raw(theta: float, omega_e: float, lead_time: float) -> Tuple[int, float]:
    """focMathLeadAngle：返回 (状态码, 提前后的角度)。失败时输出应保持 nan 不变。"""
    out = _F(float("nan"))
    ret = _lib.focMathLeadAngle(theta, omega_e, lead_time, ctypes.byref(out))
    return ret, out.value


def lead_angle_null_return() -> int:
    """out 为空时的返回值。"""
    return _lib.focMathLeadAngle(1.0, 1.0, 1.0, None)


class Ramp:
    """focspeed.c 的斜坡，单位 rad/s。*_raw 返回状态码；失败时输出应保持 nan 不变。"""

    def __init__(self, max_step: float, value: float = 0.0) -> None:
        self.ramp = _Ramp(value, max_step)

    @property
    def value(self) -> float:
        return self.ramp.value

    def start_raw(self, value: float) -> int:
        return _lib.focRampStart(ctypes.byref(self.ramp), value)

    def step_raw(self, target: float) -> Tuple[int, float]:
        out = _F(float("nan"))
        ret = _lib.focRampStep(ctypes.byref(self.ramp), target, ctypes.byref(out))
        return ret, out.value


class SpeedLoop:
    """focspeed.c 的速度环，单位 rad/s 和 A。"""

    def __init__(self, kp: float, ki_ts: float, iq_max: float, max_step: float,
                 accel_gain: float = 0.0) -> None:
        self.speed = _Speed(_Ramp(0.0, max_step), _Pi(kp, ki_ts, 0.0), accel_gain, iq_max)

    @property
    def state(self) -> Tuple[float, float]:
        """(斜坡的命令, 积分器)。"""
        return self.speed.ramp.value, self.speed.pi.integral

    @state.setter
    def state(self, value: Tuple[float, float]) -> None:
        self.speed.ramp.value, self.speed.pi.integral = value

    def start_raw(self, meas: float) -> int:
        return _lib.focSpeedStart(ctypes.byref(self.speed), meas)

    def step_raw(self, target: float, meas: float) -> Tuple[int, float]:
        out = _F(float("nan"))
        ret = _lib.focSpeedStep(ctypes.byref(self.speed), target, meas, ctypes.byref(out))
        return ret, out.value

    def step_without_out(self, target: float, meas: float) -> int:
        """iqRef 为空时的返回值。"""
        return _lib.focSpeedStep(ctypes.byref(self.speed), target, meas, None)


class SpeedController:
    """C 版速度环，接口与 speed_loop.SpeedController 一致（rpm），可以直接放进 speed_sim.simulate()。"""

    TS = 1e-3
    RAD_S = math.tau / 60.0             # 1 rpm 是多少 rad/s

    def __init__(self, kp: float, ki: float, iq_max: float, accel_rpm_s: float,
                 anti_windup: bool = True, accel_ff: float = 0.0) -> None:
        if not anti_windup:
            raise ValueError("C 版的抗饱和不能关")
        self.loop = SpeedLoop(kp, ki * self.TS, iq_max, accel_rpm_s * self.RAD_S * self.TS,
                              accel_ff / self.TS)
        self.pi = self.loop.speed.pi    # simulate() 会写 pi.integral
        self.ramp = self                # simulate() 会读 ramp.value

    @property
    def value(self) -> float:
        return self.loop.speed.ramp.value / self.RAD_S

    def start(self, measured_rpm: float) -> None:
        _check(self.loop.start_raw(measured_rpm * self.RAD_S), "focSpeedStart")

    def step(self, target_rpm: float, measured_rpm: float) -> float:
        ret, out = self.loop.step_raw(target_rpm * self.RAD_S, measured_rpm * self.RAD_S)
        _check(ret, "focSpeedStep")
        return out


def speed_null_returns() -> Tuple[int, ...]:
    """指针依次为空：focRampStart、focRampStep（2 个）、focSpeedStart、focSpeedStep（2 个）。"""
    out = _F(0.0)
    return (_lib.focRampStart(None, 0.0),
            _lib.focRampStep(None, 0.0, ctypes.byref(out)),
            _lib.focRampStep(ctypes.byref(_Ramp(0.0, 1.0)), 0.0, None),
            _lib.focSpeedStart(None, 0.0),
            _lib.focSpeedStep(None, 0.0, 0.0, ctypes.byref(out)),
            _lib.focSpeedStep(ctypes.byref(_Speed()), 0.0, 0.0, None))


class Planner:
    """focpos.c 的梯形规划，单位 rad 和 rad/s。*_raw 返回状态码。"""

    def __init__(self, max_speed: float, max_step: float, period: float = 1e-3) -> None:
        self.planner = _Planner(0.0, 0.0, max_speed, max_step, period)

    @property
    def state(self) -> Tuple[float, float]:
        """(规划的角度, 规划的转速)。"""
        return self.planner.position, self.planner.velocity

    @state.setter
    def state(self, value: Tuple[float, float]) -> None:
        self.planner.position, self.planner.velocity = value

    def start_raw(self, position: float, velocity: float) -> int:
        return _lib.focPlannerStart(ctypes.byref(self.planner), position, velocity)

    def step_raw(self, target: float) -> int:
        return _lib.focPlannerStep(ctypes.byref(self.planner), target)


class PosLoop:
    """focpos.c 的位置环，里面带速度环，单位 rad、rad/s 和 A。"""

    def __init__(self, k_pos: float, planner: Planner, speed: SpeedLoop, max_command: float) -> None:
        self.pos = _Pos(planner.planner, speed.speed, k_pos, max_command)    # 按值复制

    @property
    def state(self) -> Tuple[float, float, float, float]:
        """(规划的角度, 规划的转速, 速度环斜坡的命令, 积分器)。"""
        p, s = self.pos.planner, self.pos.speed
        return p.position, p.velocity, s.ramp.value, s.pi.integral

    @state.setter
    def state(self, value: Tuple[float, float, float, float]) -> None:
        p, s = self.pos.planner, self.pos.speed
        p.position, p.velocity, s.ramp.value, s.pi.integral = value

    def start_raw(self, meas_pos: float, meas_speed: float) -> int:
        return _lib.focPosStart(ctypes.byref(self.pos), meas_pos, meas_speed)

    def step_raw(self, target: float, meas_pos: float, meas_speed: float) -> Tuple[int, float]:
        """返回 (状态码, iq)。失败时 iq 应保持 nan 不变。"""
        out = _F(float("nan"))
        ret = _lib.focPosStep(ctypes.byref(self.pos), target, meas_pos, meas_speed, ctypes.byref(out))
        return ret, out.value

    def step_without_out(self, target: float, meas_pos: float, meas_speed: float) -> int:
        """iqRef 为空时的返回值。"""
        return _lib.focPosStep(ctypes.byref(self.pos), target, meas_pos, meas_speed, None)


def pos_null_returns() -> Tuple[int, ...]:
    """指针依次为空：focPlannerStart、focPlannerStep、focPosStart、focPosStep（2 个）。"""
    out = _F(0.0)
    return (_lib.focPlannerStart(None, 0.0, 0.0),
            _lib.focPlannerStep(None, 0.0),
            _lib.focPosStart(None, 0.0, 0.0),
            _lib.focPosStep(None, 0.0, 0.0, 0.0, ctypes.byref(out)),
            _lib.focPosStep(ctypes.byref(_Pos()), 0.0, 0.0, 0.0, None))
