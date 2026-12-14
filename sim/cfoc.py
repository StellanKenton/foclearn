"""SIL：用 ctypes 调用 MotorSlim App 里的 focmath.c，接口与 focmath.py 一致。

focmath.c 原样用 PC 上的 gcc 编成 sim/libfoc.so（不复制、不修改）；源文件比 .so
新时自动重新编译。也可以手动编译：

    gcc -O2 -shared -fPIC -Wall -Wextra -Wdouble-promotion \\
        -I ../MotorSlim/App/User/app/motorlib \\
        ../MotorSlim/App/User/app/motorlib/focmath.c -o sim/libfoc.so -lm
"""

from __future__ import annotations

import ctypes
import os
import subprocess
from typing import Tuple

_SIM_DIR = os.path.dirname(os.path.abspath(__file__))
FOC_SRC_DIR = os.path.normpath(
    os.path.join(_SIM_DIR, "..", "..", "MotorSlim", "App", "User", "app", "motorlib")
)
FOC_SRC = os.path.join(FOC_SRC_DIR, "focmath.c")
FOC_HDR = os.path.join(FOC_SRC_DIR, "focmath.h")
LIB_PATH = os.path.join(_SIM_DIR, "libfoc.so")

FOCMATH_OK = 1


class _AlphaBeta(ctypes.Structure):
    _fields_ = [("alpha", ctypes.c_float), ("beta", ctypes.c_float)]


class _Dq(ctypes.Structure):
    _fields_ = [("d", ctypes.c_float), ("q", ctypes.c_float)]


class _Abc(ctypes.Structure):
    _fields_ = [("a", ctypes.c_float), ("b", ctypes.c_float), ("c", ctypes.c_float)]


def build(force: bool = False) -> str:
    """把 focmath.c 编成 libfoc.so，已是最新时跳过。返回 .so 路径。"""
    src_mtime = max(os.path.getmtime(FOC_SRC), os.path.getmtime(FOC_HDR))
    if not force and os.path.exists(LIB_PATH) and os.path.getmtime(LIB_PATH) >= src_mtime:
        return LIB_PATH
    cmd = [
        "gcc", "-O2", "-shared", "-fPIC",
        "-Wall", "-Wextra", "-Wdouble-promotion", "-Werror",
        "-I", FOC_SRC_DIR, FOC_SRC, "-o", LIB_PATH, "-lm",
    ]
    subprocess.run(cmd, check=True)
    return LIB_PATH


_F = ctypes.c_float
_lib = ctypes.CDLL(build())
_lib.focMathClarke.argtypes = [_F, _F, ctypes.POINTER(_AlphaBeta)]
_lib.focMathInvClarke.argtypes = [_F, _F, ctypes.POINTER(_Abc)]
_lib.focMathPark.argtypes = [_F, _F, _F, ctypes.POINTER(_Dq)]
_lib.focMathInvPark.argtypes = [_F, _F, _F, ctypes.POINTER(_AlphaBeta)]
_lib.focMathSvpwm.argtypes = [_F, _F, _F, ctypes.POINTER(_Abc)]
for _fn in (_lib.focMathClarke, _lib.focMathInvClarke, _lib.focMathPark,
            _lib.focMathInvPark, _lib.focMathSvpwm):
    _fn.restype = ctypes.c_int8


def _check(ret: int, name: str) -> None:
    if ret != FOCMATH_OK:
        raise ValueError(f"{name} 返回 {ret}")


def clarke(ia: float, ib: float) -> Tuple[float, float]:
    out = _AlphaBeta()
    _check(_lib.focMathClarke(ia, ib, ctypes.byref(out)), "focMathClarke")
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
