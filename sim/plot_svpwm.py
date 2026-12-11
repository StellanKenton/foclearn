"""S0 任务 ②：SVPWM 马鞍波、线电压、SPWM 对比。

运行：.venv/bin/python sim/plot_svpwm.py
输出：sim/out/svpwm_duty.png、svpwm_line.png、spwm_vs_svpwm.png
"""

import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from focmath import inv_clarke, inv_park, svpwm

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")

VDC = 12.0
N = 721
THETA = np.linspace(0.0, 2.0 * math.pi, N)
DEG = np.degrees(THETA)


def _setup_fonts() -> None:
    from matplotlib import font_manager

    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "SimHei"):
        if name in have:
            matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    matplotlib.rcParams["axes.unicode_minus"] = False


def svpwm_duties(uq: float, vdc: float) -> np.ndarray:
    """θ 扫一圈，返回 shape (N, 3) 的 SVPWM 占空比。"""
    return np.array([svpwm(*inv_park(0.0, uq, th), vdc) for th in THETA])


def spwm_duties(uq: float, vdc: float) -> np.ndarray:
    """SPWM：d = 0.5 + u / Vdc，不限幅（为了看出超出 0–1 多少）。"""
    out = []
    for th in THETA:
        ua, ub, uc = inv_clarke(*inv_park(0.0, uq, th))
        out.append((0.5 + ua / vdc, 0.5 + ub / vdc, 0.5 + uc / vdc))
    return np.array(out)


def _svpwm_unclamped_max(uq: float, vdc: float) -> float:
    """SVPWM 限幅前的最大占空比，用来确认没有被 clamp 掩盖。"""
    m = 0.0
    for th in THETA:
        ua, ub, uc = inv_clarke(*inv_park(0.0, uq, th))
        u0 = -0.5 * (max(ua, ub, uc) + min(ua, ub, uc))
        m = max(m, max(ua, ub, uc) + u0)
    return m / vdc + 0.5


def _style(ax, ylabel: str) -> None:
    ax.set_xlim(0, 360)
    ax.set_xticks(range(0, 361, 60))
    ax.set_xlabel("电角度 θe (°)")
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")


def plot_duty(d: np.ndarray, uq: float) -> str:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (name, c) in enumerate((("da", "#1f77b4"), ("db", "#d62728"), ("dc", "#2ca02c"))):
        ax.plot(DEG, d[:, i], color=c, lw=1.6, label=name)
    ax.set_ylim(0, 1)
    ax.set_title(f"SVPWM 三相占空比（马鞍形）  ud = 0, uq = {uq:g} V, Vdc = {VDC:g} V")
    _style(ax, "占空比")
    path = os.path.join(OUT_DIR, "svpwm_duty.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_line(d: np.ndarray, uq: float) -> tuple[str, float]:
    uab = (d[:, 0] - d[:, 1]) * VDC
    # 理论：|u_ab| 峰值 = √3 × 相电压峰值 = √3 × uq，相位超前 ua 30°，ua 在 θ 时为 uq·cos(θ+90°)
    ideal = math.sqrt(3.0) * uq * np.cos(THETA + math.pi / 2.0 + math.pi / 6.0)
    err = float(np.max(np.abs(uab - ideal)))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(DEG, uab, color="#1f77b4", lw=2.2, label="u_ab = (da − db)·Vdc")
    ax.plot(DEG, ideal, color="#ff7f0e", lw=1.0, ls="--", label=f"√3·uq 正弦（理论）")
    ax.set_title(f"SVPWM 线电压 u_ab（正弦，峰值 {math.sqrt(3) * uq:.2f} V）  与理论最大偏差 {err:.1e} V")
    _style(ax, "线电压 (V)")
    path = os.path.join(OUT_DIR, "svpwm_line.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path, err


def plot_compare(uq: float) -> tuple[str, float, float]:
    d_sp = spwm_duties(uq, VDC)
    d_sv = svpwm_duties(uq, VDC)
    sp_max, sp_min = float(d_sp.max()), float(d_sp.min())
    sv_max = _svpwm_unclamped_max(uq, VDC)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.axhspan(1.0, 1.1, color="#d62728", alpha=0.08)
    ax.axhspan(-0.1, 0.0, color="#d62728", alpha=0.08)
    ax.axhline(1.0, color="gray", lw=0.8)
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.plot(DEG, d_sp[:, 0], color="#d62728", lw=1.6, label=f"SPWM da（最大 {sp_max:.3f}）")
    ax.plot(DEG, d_sv[:, 0], color="#1f77b4", lw=1.6, label=f"SVPWM da（最大 {sv_max:.3f}）")
    ax.set_ylim(-0.1, 1.1)
    ax.set_title(
        f"uq = {uq:g} V, Vdc = {VDC:g} V：SPWM 上限 Vdc/2 = {VDC / 2:.2f} V，"
        f"SVPWM 上限 Vdc/√3 = {VDC / math.sqrt(3):.2f} V"
    )
    _style(ax, "占空比")
    path = os.path.join(OUT_DIR, "spwm_vs_svpwm.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path, sp_max, sv_max


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    _setup_fonts()

    d = svpwm_duties(6.0, VDC)
    p1 = plot_duty(d, 6.0)
    p2, err = plot_line(d, 6.0)
    p3, sp_max, sv_max = plot_compare(6.5)

    print(f"uq = 6.0 V：占空比范围 {d.min():.4f} ~ {d.max():.4f}；线电压与理论正弦最大偏差 {err:.2e} V")
    print(f"uq = 6.5 V：SPWM 最大 {sp_max:.4f}（{'超出' if sp_max > 1 else '未超出'} 0–1），"
          f"SVPWM 最大 {sv_max:.4f}（{'超出' if sv_max > 1 else '未超出'} 0–1）")
    for p in (p1, p2, p3):
        print("已保存", p)


if __name__ == "__main__":
    main()
