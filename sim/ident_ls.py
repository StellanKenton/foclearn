"""Fit the d-axis inductance from "motor step <mV1> <mV2>" captures.

The rotor is aligned at theta = 0, so the winding is a plain RL circuit:

    i(t) = i0 + di * (1 - exp(-(t - t0) / tau)),    L = tau * Rs

The duty written at t = 0 is loaded at the next valley, so t0 = 25 us.

Usage: python ident_ls.py CSV [CSV ...] --rs 2.787 [--ref 0.9] [--png out.svg]
"""

import argparse
from typing import Dict, List, Tuple

import numpy as np

from ident_rs import load_csv

T0_MS = 0.025
FIT_FROM_MS = -5.0
FIT_TO_MS = 10.0


def d_current(cap: Dict[str, np.ndarray]) -> np.ndarray:
    """id at theta = 0 from all three phases."""
    return (2.0 * cap["ia"] - cap["ib"] - cap["ic"]) / 3.0


def solve(t: np.ndarray, i: np.ndarray, tau: float, t0: float) -> Tuple[np.ndarray, float]:
    """Best i0 and di for one tau (linear), with the RMS residual."""
    s = np.where(t > t0, 1.0 - np.exp(-np.clip(t - t0, 0.0, None) / tau), 0.0)
    a = np.c_[np.ones_like(t), s]
    x = np.linalg.lstsq(a, i, rcond=None)[0]
    return x, float(np.sqrt(np.mean((a @ x - i) ** 2)))


def fit_tau(t: np.ndarray, i: np.ndarray, t0: float = T0_MS) -> Tuple[float, float, float, float]:
    """Return tau (ms), i0, di and the RMS residual (A)."""
    lo, hi = 0.05, 2.0
    for _ in range(6):
        grid = np.linspace(lo, hi, 41)
        k = int(np.argmin([solve(t, i, g, t0)[1] for g in grid]))
        lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, 40)]
    tau = 0.5 * (lo + hi)
    x, rms = solve(t, i, tau, t0)
    return tau, float(x[0]), float(x[1]), rms


def plot(caps: List[Dict[str, np.ndarray]], tau: float, i0: float, di: float, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for n, cap in enumerate(caps):
        ax.plot(cap["t_ms"], d_current(cap), ".", ms=4, color="#9bb8d9", label="" if n else f"{len(caps)} captures")
    ax.plot(caps[0]["t_ms"], np.mean([d_current(c) for c in caps], axis=0), "o", ms=5, label="mean of the captures")
    t = np.linspace(-0.5, 3.0, 701)
    ax.plot(t, i0 + di * np.where(t > T0_MS, 1.0 - np.exp(-np.clip(t - T0_MS, 0.0, None) / tau), 0.0), "k-",
            label=f"fit of the mean, tau = {tau:.3f} ms")
    ax.set(xlabel="t (ms), 0 = beat that writes the new duty", ylabel="id (A)", xlim=(-0.5, 3.0))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--rs", type=float, required=True, help="Rs in ohm, slope of ident_rs.py")
    ap.add_argument("--ref", type=float, default=None, help="reference L in mH, checked to +-20 %%")
    ap.add_argument("--png", default="", help="save the plot here (png or svg)")
    args = ap.parse_args()

    caps = [load_csv(p) for p in args.csv]
    t = caps[0]["t_ms"]
    m = (t >= FIT_FROM_MS) & (t <= FIT_TO_MS)
    print(" #  tau(id)  tau(ia)    i0      i1    rms/mA  pre-slope/mA  late-drift/mA")
    taus = []
    for n, cap in enumerate(caps):
        if np.ptp(cap["ud"][t < 0.0]) > 1e-6 or np.ptp(cap["ud"][t >= 0.0]) > 1e-6:
            raise ValueError(f"{args.csv[n]}: ud is not one step at t = 0")
        i = d_current(cap)
        tau, i0, di, rms = fit_tau(t[m], i[m])
        tau_a = fit_tau(t[m], cap["ia"][m])[0]
        pre = i[t < 0.0]
        drift = i[t >= 30.0].mean() - i[(t >= 5.0) & (t < 15.0)].mean()
        taus.append(tau)
        print(f"{n + 1:2d}  {tau:6.3f}   {tau_a:6.3f}  {i0:6.3f}  {i0 + di:6.3f}  {1e3 * rms:6.1f}"
              f"  {1e3 * (pre[pre.size // 2:].mean() - pre[:pre.size // 2].mean()):10.1f}  {1e3 * drift:12.1f}")
    mean = np.mean([d_current(c) for c in caps], axis=0)
    tau, i0, di, rms = fit_tau(t[m], mean[m])
    avg, spread = float(np.mean(taus)), float(np.ptp(taus))
    sd = float(np.std(taus, ddof=1)) if len(taus) > 1 else float("nan")
    ls = avg * args.rs
    print(f"tau = {avg:.3f} ms (max - min {100.0 * spread / avg:.1f} %), fit of the mean curve {tau:.3f} ms, rms {1e3 * rms:.1f} mA")
    print(f"one capture: sd {100.0 * sd / avg:.1f} %; mean of {len(taus)}: +-{100.0 * sd / avg / len(taus) ** 0.5:.1f} %")
    print(f"L = {ls:.3f} mH with Rs = {args.rs:.3f} ohm")
    if args.ref:
        dev = 100.0 * (ls / args.ref - 1.0)
        print(f"vs {args.ref:.2f} mH: {dev:+.1f} % -> {'PASS' if abs(dev) <= 20.0 else 'FAIL'} (+-20 %)")
    if args.png:
        plot(caps, tau, i0, di, args.png)


if __name__ == "__main__":
    main()
