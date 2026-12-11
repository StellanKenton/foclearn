"""完整电压链路仿真：不直接给电机模型 ud / uq，而是模拟板子上实际发生的链路。

链路：
    (ud_cmd, uq_cmd) ─▶ inv_park(θe) ─▶ svpwm ─▶ 占空比 da / db / dc
        ─▶ 三相平均相电压 ux = Vdc · (dx − (da + db + dc) / 3)
        ─▶ clarke ─▶ park(θe) ─▶ 电机模型 Pmsm

运行：
    .venv/bin/python sim/chain.py
输出：
    sim/out/chain_step.png
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass
from typing import Tuple

try:
    from .focmath import clarke, inv_park, park, svpwm
    from .pmsm import Pmsm
except ImportError:
    from focmath import clarke, inv_park, park, svpwm
    from pmsm import Pmsm

_TWO_PI = 2.0 * math.pi
_RAD_S_TO_RPM = 60.0 / _TWO_PI
_SQRT3 = math.sqrt(3.0)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
DEFAULT_SAVE_PATH = os.path.join(OUT_DIR, "chain_step.png")


@dataclass(frozen=True)
class VoltageChainSample:
    """单步电压链路中间量与还原结果。"""

    u_alpha_cmd: float
    u_beta_cmd: float
    da: float
    db: float
    dc: float
    ua: float
    ub: float
    uc: float
    u_alpha: float
    u_beta: float
    ud: float
    uq: float


def voltage_chain(
    ud_cmd: float,
    uq_cmd: float,
    theta_e: float,
    vdc: float,
) -> VoltageChainSample:
    """执行一次板级电压链路：
    (ud_cmd, uq_cmd) -> inv_park -> svpwm -> 三相平均相电压 -> clarke -> park。
    """
    # 1. dq 指令电压经逆 Park 变换到静止 αβ 坐标系
    u_alpha_cmd, u_beta_cmd = inv_park(ud_cmd, uq_cmd, theta_e)

    # 2. SVPWM 生成三相占空比 (0 ~ 1)
    da, db, dc = svpwm(u_alpha_cmd, u_beta_cmd, vdc)

    # 3. 逆变器桥臂平均电压减去中性点共模电压，得到三相平均相电压
    #    ux = Vdc * (dx - (da + db + dc) / 3)，天然满足 ua + ub + uc = 0
    d_avg = (da + db + dc) / 3.0
    ua = vdc * (da - d_avg)
    ub = vdc * (db - d_avg)
    uc = vdc * (dc - d_avg)

    # 4. 三相平均相电压经 Clarke + Park 还原到电机转子 dq 坐标系
    u_alpha, u_beta = clarke(ua, ub)
    ud, uq = park(u_alpha, u_beta, theta_e)

    return VoltageChainSample(
        u_alpha_cmd=u_alpha_cmd,
        u_beta_cmd=u_beta_cmd,
        da=da,
        db=db,
        dc=dc,
        ua=ua,
        ub=ub,
        uc=uc,
        u_alpha=u_alpha,
        u_beta=u_beta,
        ud=ud,
        uq=uq,
    )


def make_2804_motor() -> Pmsm:
    """构造与 pmsm.py 一致的 2804 电机参数实例。"""
    return Pmsm(
        Pn=7,
        Rs=2.55,
        Ld=0.9e-3,
        Lq=0.9e-3,
        psi_f=0.0035,
        J=3.7e-6,
        B=0.0,
    )


def _configure_matplotlib_fonts() -> None:
    import matplotlib
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    candidates = [
        "Noto Sans CJK SC",
        "Noto Serif CJK SC",
        "Noto Sans CJK JP",
        "Noto Sans CJK KR",
        "WenQuanYi Micro Hei",
        "SimHei",
        "Microsoft YaHei",
        "PingFang SC",
        "DejaVu Sans",
    ]
    chosen = [name for name in candidates if name in available]
    if chosen:
        matplotlib.rcParams["font.sans-serif"] = chosen
    matplotlib.rcParams["axes.unicode_minus"] = False


def run_chain_experiment(
    ud_cmd: float = 0.0,
    uq_cmd: float = 1.0,
    vdc: float = 12.0,
    duration: float = 0.1,
    dt: float = 1e-6,
    tl: float = 0.0,
    save_path: str | None = DEFAULT_SAVE_PATH,
    show: bool = False,
) -> Tuple[Pmsm, Pmsm]:
    """运行全链路阶跃仿真，并与直给 (ud, uq) 的电机模型逐拍对比。"""
    motor_chain = make_2804_motor()
    motor_direct = make_2804_motor()

    steps = int(round(duration / dt))
    n = steps + 1

    t_ms = [0.0] * n
    iq_chain = [0.0] * n
    rpm_chain = [0.0] * n
    iq_direct = [0.0] * n
    rpm_direct = [0.0] * n

    da_hist = [0.0] * n
    db_hist = [0.0] * n
    dc_hist = [0.0] * n
    ua_hist = [0.0] * n
    ub_hist = [0.0] * n
    uc_hist = [0.0] * n

    max_ud_err = 0.0
    max_uq_err = 0.0
    max_iq_diff = 0.0
    max_id_diff = 0.0
    max_rpm_diff = 0.0

    for k in range(steps):
        # 依据当前电角度执行完整电压链路
        sample = voltage_chain(ud_cmd, uq_cmd, motor_chain.theta_e, vdc)

        da_hist[k] = sample.da
        db_hist[k] = sample.db
        dc_hist[k] = sample.dc
        ua_hist[k] = sample.ua
        ub_hist[k] = sample.ub
        uc_hist[k] = sample.uc

        ud_err = abs(sample.ud - ud_cmd)
        uq_err = abs(sample.uq - uq_cmd)
        if ud_err > max_ud_err:
            max_ud_err = ud_err
        if uq_err > max_uq_err:
            max_uq_err = uq_err

        # 用链路还原出的 (ud, uq) 驱动电机模型，并与直给 (ud_cmd, uq_cmd) 对照
        motor_chain.step(ud=sample.ud, uq=sample.uq, dt=dt, tl=tl)
        motor_direct.step(ud=ud_cmd, uq=uq_cmd, dt=dt, tl=tl)

        idx = k + 1
        t_ms[idx] = idx * dt * 1e3
        iq_chain[idx] = motor_chain.iq
        rpm_chain[idx] = motor_chain.rpm
        iq_direct[idx] = motor_direct.iq
        rpm_direct[idx] = motor_direct.rpm

        iq_diff = abs(motor_chain.iq - motor_direct.iq)
        id_diff = abs(motor_chain.id - motor_direct.id)
        rpm_diff = abs(motor_chain.rpm - motor_direct.rpm)
        if iq_diff > max_iq_diff:
            max_iq_diff = iq_diff
        if id_diff > max_id_diff:
            max_id_diff = id_diff
        if rpm_diff > max_rpm_diff:
            max_rpm_diff = rpm_diff

    # 补齐末尾时刻的占空比与相电压采样
    last_sample = voltage_chain(ud_cmd, uq_cmd, motor_chain.theta_e, vdc)
    da_hist[steps] = last_sample.da
    db_hist[steps] = last_sample.db
    dc_hist[steps] = last_sample.dc
    ua_hist[steps] = last_sample.ua
    ub_hist[steps] = last_sample.ub
    uc_hist[steps] = last_sample.uc

    u_mag = math.hypot(ud_cmd, uq_cmd)
    u_linear_max = vdc / _SQRT3
    in_linear = u_mag <= u_linear_max + 1e-12

    iq_peak = max(iq_chain)
    iq_peak_t_ms = t_ms[iq_chain.index(iq_peak)]
    steady_omega_e = uq_cmd / motor_chain.psi_f
    steady_rpm_theory = (steady_omega_e / motor_chain.Pn) * _RAD_S_TO_RPM

    duty_min = min(min(da_hist), min(db_hist), min(dc_hist))
    duty_max = max(max(da_hist), max(db_hist), max(dc_hist))

    print(
        f"仿真完成：T = {duration:.3f} s, dt = {dt * 1e6:.1f} us, 步数 = {steps}, "
        f"Vdc = {vdc:g} V, ud_cmd = {ud_cmd:g} V, uq_cmd = {uq_cmd:g} V"
    )
    print(
        f"调制状态：|u| = {u_mag:.3f} V, SVPWM 线性上限 Vdc/√3 = {u_linear_max:.3f} V "
        f"（{'线性区' if in_linear else '过调制饱和'}），占空比范围 {duty_min:.4f} ~ {duty_max:.4f}"
    )
    print(
        f"链路电压往返最大误差：max|ud − ud_cmd| = {max_ud_err:.2e} V, "
        f"max|uq − uq_cmd| = {max_uq_err:.2e} V"
    )
    print(
        f"与直给模型最大偏差：max|Δid| = {max_id_diff:.2e} A, "
        f"max|Δiq| = {max_iq_diff:.2e} A, max|Δrpm| = {max_rpm_diff:.2e} rpm"
    )
    print(f"峰值电流 iq_max = {iq_peak:.4f} A (t = {iq_peak_t_ms:.3f} ms)")
    print(
        f"终值状态：id = {motor_chain.id:.6f} A, iq = {motor_chain.iq:.6f} A, "
        f"omega_e = {motor_chain.omega_e:.2f} rad/s, omega_m = {motor_chain.omega_m:.2f} rad/s, "
        f"转速 = {motor_chain.rpm:.2f} rpm（空载理论稳态 ≈ {steady_rpm_theory:.2f} rpm）"
    )

    if in_linear:
        assert max_ud_err < 1e-12, f"线性区 ud 往返误差异常：{max_ud_err}"
        assert max_uq_err < 1e-12, f"线性区 uq 往返误差异常：{max_uq_err}"
        assert max_iq_diff < 1e-10, f"线性区 iq 与直给模型偏差异常：{max_iq_diff}"
        assert max_rpm_diff < 1e-8, f"线性区转速与直给模型偏差异常：{max_rpm_diff}"

    if save_path or show:
        import matplotlib

        if not show and not os.environ.get("MPLBACKEND"):
            matplotlib.use("Agg")
        _configure_matplotlib_fonts()
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
        ax_iq, ax_rpm, ax_duty, ax_uabc = axes
        fig.suptitle(
            f"完整电压链路仿真：ud = {ud_cmd:g} V, uq = {uq_cmd:g} V, Vdc = {vdc:g} V "
            f"（与直给模型 max|Δiq| = {max_iq_diff:.1e} A）"
        )

        # 1. q 轴电流对比
        ax_iq.plot(t_ms, iq_chain, color="#1f77b4", lw=2.0, label="iq（全链路 SVPWM）")
        ax_iq.plot(
            t_ms,
            iq_direct,
            color="#ff7f0e",
            lw=1.1,
            ls="--",
            label="iq（直给 ud/uq 对照）",
        )
        ax_iq.axhline(0.0, color="gray", ls="--", lw=0.8, alpha=0.5)
        ax_iq.set_ylabel("iq (A)")
        ax_iq.grid(True, ls="--", alpha=0.4)
        ax_iq.legend(loc="upper right")

        # 2. 转速对比
        ax_rpm.plot(t_ms, rpm_chain, color="#d62728", lw=2.0, label="转速（全链路 SVPWM）")
        ax_rpm.plot(
            t_ms,
            rpm_direct,
            color="#1f77b4",
            lw=1.1,
            ls="--",
            label="转速（直给 ud/uq 对照）",
        )
        if tl == 0.0 and motor_chain.B == 0.0 and in_linear:
            ax_rpm.axhline(
                steady_rpm_theory,
                color="#2ca02c",
                ls="--",
                lw=1.0,
                label=f"空载理论稳态 ({steady_rpm_theory:.1f} rpm)",
            )
        ax_rpm.set_ylabel("转速 (rpm)")
        ax_rpm.grid(True, ls="--", alpha=0.4)
        ax_rpm.legend(loc="lower right")

        # 3. 三相 SVPWM 占空比
        ax_duty.plot(t_ms, da_hist, color="#1f77b4", lw=1.3, label="da")
        ax_duty.plot(t_ms, db_hist, color="#d62728", lw=1.3, label="db")
        ax_duty.plot(t_ms, dc_hist, color="#2ca02c", lw=1.3, label="dc")
        ax_duty.axhline(0.5, color="gray", ls="--", lw=0.8, alpha=0.5)
        ax_duty.set_ylabel("占空比")
        ax_duty.grid(True, ls="--", alpha=0.4)
        ax_duty.legend(loc="upper right", ncol=3)

        # 4. 三相平均相电压 ux = Vdc * (dx - (da + db + dc) / 3)
        ax_uabc.plot(t_ms, ua_hist, color="#1f77b4", lw=1.3, label="ua")
        ax_uabc.plot(t_ms, ub_hist, color="#d62728", lw=1.3, label="ub")
        ax_uabc.plot(t_ms, uc_hist, color="#2ca02c", lw=1.3, label="uc")
        ax_uabc.axhline(0.0, color="gray", ls="--", lw=0.8, alpha=0.5)
        ax_uabc.set_xlabel("时间 (ms)")
        ax_uabc.set_ylabel("三相相电压 (V)")
        ax_uabc.grid(True, ls="--", alpha=0.4)
        ax_uabc.legend(loc="upper right", ncol=3)

        fig.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            fig.savefig(save_path, dpi=150)
            print(f"曲线已保存至：{save_path}")

        if show:
            plt.show()
        else:
            plt.close(fig)

    return motor_chain, motor_direct


def main() -> None:
    parser = argparse.ArgumentParser(
        description="完整 SVPWM 电压链路 PMSM 阶跃响应仿真"
    )
    parser.add_argument("--ud", type=float, default=0.0, help="d 轴指令电压 (V)")
    parser.add_argument("--uq", type=float, default=1.0, help="q 轴指令电压 (V)")
    parser.add_argument("--vdc", type=float, default=12.0, help="母线电压 Vdc (V)")
    parser.add_argument("--duration", type=float, default=0.1, help="仿真时长 (s)")
    parser.add_argument("--dt", type=float, default=1e-6, help="仿真步长 (s)")
    parser.add_argument("--tl", type=float, default=0.0, help="负载转矩 (N·m)")
    parser.add_argument(
        "--save",
        type=str,
        default=DEFAULT_SAVE_PATH,
        help="图像保存路径（默认 sim/out/chain_step.png，传空字符串则不保存）",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="弹出图形窗口显示曲线",
    )
    args = parser.parse_args()

    run_chain_experiment(
        ud_cmd=args.ud,
        uq_cmd=args.uq,
        vdc=args.vdc,
        duration=args.duration,
        dt=args.dt,
        tl=args.tl,
        save_path=args.save or None,
        show=args.show,
    )


if __name__ == "__main__":
    main()
