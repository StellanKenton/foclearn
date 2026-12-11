"""永磁同步电机（PMSM）dq 轴状态方程仿真模型。

状态方程（前向欧拉离散）：
    omega_e     = Pn * omega_m
    Te          = 1.5 * Pn * (psi_f * iq + (Ld - Lq) * id * iq)
    did / dt    = (ud - Rs * id + omega_e * Lq * iq) / Ld
    diq / dt    = (uq - Rs * iq - omega_e * (Ld * id + psi_f)) / Lq
    domega_m/dt = (Te - tl - B * omega_m) / J
    dtheta_e/dt = omega_e
"""

from __future__ import annotations

import argparse
import math
import os
from typing import Tuple

_TWO_PI = 2.0 * math.pi
_RAD_S_TO_RPM = 60.0 / _TWO_PI


class Pmsm:
    """dq 坐标系下的永磁同步电机（PMSM）连续时间状态空间模型（前向欧拉步进）。"""

    def __init__(
        self,
        Pn: int,
        Rs: float,
        Ld: float,
        Lq: float,
        psi_f: float,
        J: float,
        B: float = 0.0,
    ) -> None:
        if Pn <= 0:
            raise ValueError(f"极对数 Pn 必须大于 0，当前值为 {Pn}")
        if Rs < 0.0:
            raise ValueError(f"定子电阻 Rs 不能为负，当前值为 {Rs}")
        if Ld <= 0.0 or Lq <= 0.0:
            raise ValueError(f"电感 Ld、Lq 必须大于 0，当前值为 Ld={Ld}, Lq={Lq}")
        if J <= 0.0:
            raise ValueError(f"转动惯量 J 必须大于 0，当前值为 {J}")
        if B < 0.0:
            raise ValueError(f"粘滞阻尼系数 B 不能为负，当前值为 {B}")

        # 电机参数
        self.Pn = Pn
        self.Rs = Rs
        self.Ld = Ld
        self.Lq = Lq
        self.psi_f = psi_f
        self.J = J
        self.B = B

        # 状态变量：d/q 轴电流 (A)、机械角速度 (rad/s)、电角度 (rad)
        self.id = 0.0
        self.iq = 0.0
        self.omega_m = 0.0
        self.theta_e = 0.0

    @property
    def omega_e(self) -> float:
        """电角速度 (rad/s)。"""
        return self.Pn * self.omega_m

    @property
    def rpm(self) -> float:
        """机械转速 (rpm)。"""
        return self.omega_m * _RAD_S_TO_RPM

    @property
    def te(self) -> float:
        """当前电磁转矩 Te (N·m)。"""
        return 1.5 * self.Pn * (
            self.psi_f * self.iq + (self.Ld - self.Lq) * self.id * self.iq
        )

    def reset(
        self,
        id: float = 0.0,
        iq: float = 0.0,
        omega_m: float = 0.0,
        theta_e: float = 0.0,
    ) -> None:
        """重置电机状态。"""
        self.id = float(id)
        self.iq = float(iq)
        self.omega_m = float(omega_m)
        self.theta_e = float(theta_e) % _TWO_PI

    def step(
        self,
        ud: float,
        uq: float,
        dt: float,
        tl: float = 0.0,
    ) -> Tuple[float, float, float, float]:
        """用前向欧拉法推进一个仿真步长 dt。

        参数:
            ud: d 轴电压 (V)
            uq: q 轴电压 (V)
            dt: 仿真步长 (s)
            tl: 负载转矩 T_L (N·m)，默认 0

        返回:
            更新后的状态元组 (id, iq, omega_m, theta_e)
        """
        omega_e = self.Pn * self.omega_m
        te = 1.5 * self.Pn * (
            self.psi_f * self.iq + (self.Ld - self.Lq) * self.id * self.iq
        )

        did_dt = (ud - self.Rs * self.id + omega_e * self.Lq * self.iq) / self.Ld
        diq_dt = (
            uq - self.Rs * self.iq - omega_e * (self.Ld * self.id + self.psi_f)
        ) / self.Lq
        domega_m_dt = (te - tl - self.B * self.omega_m) / self.J
        dtheta_e_dt = omega_e

        self.id += did_dt * dt
        self.iq += diq_dt * dt
        self.omega_m += domega_m_dt * dt
        self.theta_e = (self.theta_e + dtheta_e_dt * dt) % _TWO_PI

        return self.id, self.iq, self.omega_m, self.theta_e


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


def run_step_experiment(
    ud: float = 0.0,
    uq: float = 1.0,
    duration: float = 0.1,
    dt: float = 1e-6,
    tl: float = 0.0,
    save_path: str | None = None,
    show: bool = True,
) -> None:
    """运行 2804 电机电压阶跃仿真并绘制 iq 与转速（rpm）曲线。"""
    # 2804 电机参数
    motor = Pmsm(
        Pn=7,
        Rs=2.55,
        Ld=0.9e-3,
        Lq=0.9e-3,
        psi_f=0.0035,
        J=3.7e-6,
        B=0.0,
    )

    steps = int(round(duration / dt))
    t_ms = [0.0] * (steps + 1)
    iq_hist = [0.0] * (steps + 1)
    rpm_hist = [0.0] * (steps + 1)

    t_ms[0] = 0.0
    iq_hist[0] = motor.iq
    rpm_hist[0] = motor.rpm

    for k in range(1, steps + 1):
        motor.step(ud=ud, uq=uq, dt=dt, tl=tl)
        t_ms[k] = k * dt * 1e3
        iq_hist[k] = motor.iq
        rpm_hist[k] = motor.rpm

    iq_peak = max(iq_hist)
    iq_peak_t_ms = t_ms[iq_hist.index(iq_peak)]
    steady_omega_e = uq / motor.psi_f
    steady_rpm_theory = (steady_omega_e / motor.Pn) * _RAD_S_TO_RPM

    print(
        f"仿真完成：T = {duration:.3f} s, dt = {dt * 1e6:.1f} us, 步数 = {steps}"
    )
    print(f"峰值电流 iq_max = {iq_peak:.4f} A (t = {iq_peak_t_ms:.3f} ms)")
    print(
        f"终值状态：id = {motor.id:.6f} A, iq = {motor.iq:.6f} A, "
        f"omega_e = {motor.omega_e:.2f} rad/s, omega_m = {motor.omega_m:.2f} rad/s, "
        f"转速 = {motor.rpm:.2f} rpm（空载理论稳态 ≈ {steady_rpm_theory:.2f} rpm）"
    )

    import matplotlib

    if not show and not os.environ.get("MPLBACKEND"):
        matplotlib.use("Agg")
    _configure_matplotlib_fonts()
    import matplotlib.pyplot as plt

    fig, (ax_iq, ax_rpm) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    fig.suptitle(
        f"2804 PMSM 阶跃响应 (ud = {ud:g} V, uq = {uq:g} V, dt = {dt * 1e6:g} µs)"
    )

    ax_iq.plot(t_ms, iq_hist, color="#1f77b4", linewidth=1.6, label=r"$i_q$")
    ax_iq.axhline(0.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax_iq.set_ylabel("q 轴电流 iq (A)")
    ax_iq.grid(True, linestyle="--", alpha=0.4)
    ax_iq.legend(loc="upper right")

    ax_rpm.plot(t_ms, rpm_hist, color="#d62728", linewidth=1.6, label="转速 (rpm)")
    if tl == 0.0 and motor.B == 0.0:
        ax_rpm.axhline(
            steady_rpm_theory,
            color="#2ca02c",
            linestyle="--",
            linewidth=1.1,
            label=f"空载理论稳态 ({steady_rpm_theory:.1f} rpm)",
        )
    ax_rpm.set_xlabel("时间 (ms)")
    ax_rpm.set_ylabel("转速 (rpm)")
    ax_rpm.grid(True, linestyle="--", alpha=0.4)
    ax_rpm.legend(loc="lower right")

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"曲线已保存至：{save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="2804 PMSM 状态方程阶跃响应仿真")
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="将图像保存到指定文件路径（如 pmsm.png）",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="不弹出图形窗口（适合无界面环境仅保存图像）",
    )
    args = parser.parse_args()

    run_step_experiment(
        ud=0.0,
        uq=1.0,
        duration=0.1,
        dt=1e-6,
        tl=0.0,
        save_path=args.save,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
