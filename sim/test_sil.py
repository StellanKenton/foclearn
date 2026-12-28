"""S0 任务 ⑥：SIL，C 版 focmath（libfoc.so）与 Python 版逐点对比。

1. 10000 组随机输入，六个函数 C 版与 Python 版各算一遍，统计最大误差（要求 < 1e-5）。
2. 把 ④ 链路里的 inv_park、svpwm 换成 C 版，重跑 uq = 1 V 阶跃，
   转速曲线与 Python 版链路相比最大相差 < 0.1%（相对稳态转速）。

运行：.venv/bin/python sim/test_sil.py
输出：sim/out/sil_chain.png
"""

from __future__ import annotations

import ctypes
import math
import os
import random

try:
    from . import cfoc
    from . import focmath as pyfoc
    from .chain import make_2804_motor
except ImportError:
    import cfoc
    import focmath as pyfoc
    from chain import make_2804_motor

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")

N_RANDOM = 10000
SEED = 20261211
TOL_POINT = 1e-5
TOL_RPM_REL = 1e-3

VDC_CHAIN = 12.0
UQ_CHAIN = 1.0
DT = 1e-6
DURATION = 0.1


def _max_err(a, b) -> float:
    return max(abs(x - y) for x, y in zip(a, b))


def random_compare() -> bool:
    rng = random.Random(SEED)
    worst = {name: 0.0 for name in ("clarke", "clarke3", "inv_clarke", "park", "inv_park", "svpwm")}

    for _ in range(N_RANDOM):
        theta = rng.uniform(0.0, 2.0 * math.pi)
        x = rng.uniform(-7.0, 7.0)
        y = rng.uniform(-7.0, 7.0)
        vdc = rng.uniform(10.0, 17.0)

        # ctypes 以 float32 传参：Python 侧也用同一组 float32 量化后的输入，只比较计算误差
        theta, x, y, vdc = (_f32(v) for v in (theta, x, y, vdc))

        worst["clarke"] = max(worst["clarke"], _max_err(cfoc.clarke(x, y), pyfoc.clarke(x, y)))
        # vdc 在这里只当作第三相的随机数，三相之和不为 0
        worst["clarke3"] = max(worst["clarke3"],
                               _max_err(cfoc.clarke3(x, y, vdc), pyfoc.clarke3(x, y, vdc)))
        worst["inv_clarke"] = max(worst["inv_clarke"],
                                  _max_err(cfoc.inv_clarke(x, y), pyfoc.inv_clarke(x, y)))
        worst["park"] = max(worst["park"],
                            _max_err(cfoc.park(x, y, theta), pyfoc.park(x, y, theta)))
        worst["inv_park"] = max(worst["inv_park"],
                                _max_err(cfoc.inv_park(x, y, theta), pyfoc.inv_park(x, y, theta)))
        worst["svpwm"] = max(worst["svpwm"],
                             _max_err(cfoc.svpwm(x, y, vdc), pyfoc.svpwm(x, y, vdc)))

    print(f"[1] {N_RANDOM} 组随机输入（θ 0–2π，电压 ±7 V，Vdc 10–17 V），C 与 Python 最大误差：")
    ok = True
    for name, err in worst.items():
        flag = "OK" if err < TOL_POINT else "FAIL"
        ok = ok and err < TOL_POINT
        print(f"    {name:<10} {err:.3e}  {flag}")
    return ok


def _f32(v: float) -> float:
    return ctypes.c_float(v).value


def _chain_step(inv_park, svpwm, motor, vdc: float) -> None:
    """一拍电压链路：inv_park → svpwm → 三相平均相电压 → clarke → park → 电机模型。"""
    theta = motor.theta_e
    u_alpha, u_beta = inv_park(0.0, UQ_CHAIN, theta)
    da, db, dc = svpwm(u_alpha, u_beta, vdc)
    d_avg = (da + db + dc) / 3.0
    ua = vdc * (da - d_avg)
    ub = vdc * (db - d_avg)
    ud, uq = pyfoc.park(*pyfoc.clarke(ua, ub), theta)
    motor.step(ud=ud, uq=uq, dt=DT)


def chain_compare() -> bool:
    motor_py = make_2804_motor()
    motor_c = make_2804_motor()
    steps = int(round(DURATION / DT))
    decim = 100
    t_ms, rpm_py, rpm_c = [0.0], [0.0], [0.0]
    max_diff = 0.0

    for k in range(1, steps + 1):
        _chain_step(pyfoc.inv_park, pyfoc.svpwm, motor_py, VDC_CHAIN)
        _chain_step(cfoc.inv_park, cfoc.svpwm, motor_c, VDC_CHAIN)
        max_diff = max(max_diff, abs(motor_c.rpm - motor_py.rpm))
        if k % decim == 0:
            t_ms.append(k * DT * 1e3)
            rpm_py.append(motor_py.rpm)
            rpm_c.append(motor_c.rpm)

    rel = max_diff / abs(motor_py.rpm)
    ok = rel < TOL_RPM_REL
    print(f"[2] uq = {UQ_CHAIN:g} V 链路，inv_park + svpwm 换成 C 版：")
    print(f"    终值转速 Python {motor_py.rpm:.3f} rpm，C {motor_c.rpm:.3f} rpm")
    print(f"    最大转速差 {max_diff:.3e} rpm = 稳态的 {rel * 100:.2e} %  {'OK' if ok else 'FAIL'}")

    _plot(t_ms, rpm_py, rpm_c, max_diff)
    return ok


def _plot(t_ms, rpm_py, rpm_c, max_diff) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt

    have = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [n for n in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei") if n in have]
    if fonts:
        matplotlib.rcParams["font.sans-serif"] = fonts
    matplotlib.rcParams["axes.unicode_minus"] = False

    fig, (ax, ax_d) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax.plot(t_ms, rpm_py, lw=2.0, label="Python focmath")
    ax.plot(t_ms, rpm_c, lw=1.0, ls="--", label="C focmath（libfoc.so）")
    ax.set_ylabel("转速 (rpm)")
    ax.set_title(f"SIL：uq = {UQ_CHAIN:g} V 链路，C 与 Python 最大转速差 {max_diff:.1e} rpm")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(loc="lower right")
    ax_d.plot(t_ms, [c - p for c, p in zip(rpm_c, rpm_py)], lw=1.0, color="#d62728")
    ax_d.set_ylabel("C − Python (rpm)")
    ax_d.set_xlabel("时间 (ms)")
    ax_d.grid(True, ls="--", alpha=0.4)
    fig.tight_layout()
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "sil_chain.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"    曲线已保存：{path}")


def main() -> None:
    ok = random_compare()
    ok = chain_compare() and ok
    print("SIL 通过" if ok else "SIL 未通过")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
