"""Fit the phase resistance Rs from "motor hold 0 <mV>" captures.

Each capture CSV (written by msupper.grab) holds one static d-axis voltage at
theta = 0, where id = ia. The steady currents of all captures are fitted with

    ud = Rs * ia + dV

The slope is Rs; the intercept is the voltage lost to dead time.

Usage: python ident_rs.py CSV [CSV ...] [--ref 2.78] [--png out.png]
"""

import argparse
import csv
import os
from typing import Dict, List, Tuple

import numpy as np

STEADY_FROM_MS = 20.0   # the rotor has settled by then (S1 captures)


def load_csv(path: str) -> Dict[str, np.ndarray]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def steady_point(cap: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Average the steady part. drift = second half minus first half, in A."""
    m = cap["t_ms"] >= STEADY_FROM_MS
    ud, theta = cap["ud"][m], cap["theta"][m]
    if not m.any() or np.ptp(ud) > 1e-6 or ud[0] <= 0.0 or np.any(theta != 0.0):
        raise ValueError("not a steady hold at theta = 0")
    ia = cap["ia"][m]
    half = ia.size // 2
    return {
        "ud": float(ud[0]),
        "ia": float(ia.mean()),
        "ib": float(cap["ib"][m].mean()),
        "ic": float(cap["ic"][m].mean()),
        "vbus": float(cap["vbus"][m].mean()),
        "drift": float(ia[half:].mean() - ia[:half].mean()),
    }


def fit_rs(ud: np.ndarray, ia: np.ndarray) -> Tuple[float, float, np.ndarray]:
    """Return slope (ohm), intercept (V) and the residuals in A."""
    rs, dv = np.polyfit(ia, ud, 1)
    return float(rs), float(dv), ia - (ud - dv) / rs


def plot(points: List[Dict[str, float]], rs: float, dv: float, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ia = np.array([p["ia"] for p in points])
    ud = np.array([p["ud"] for p in points])
    line = np.array([0.0, ia.max() * 1.05])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(line, rs * line + dv, "-", label=f"ud = {rs:.3f} ia + {dv:.3f}")
    ax.plot(ia, ud, "o", label="measured")
    ax.set(xlabel="steady ia (A)", ylabel="command ud (V)", xlim=(0, None), ylim=(0, None))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", help="captures in the order they were taken")
    ap.add_argument("--ref", type=float, default=None, help="reference Rs in ohm, checked to +-10 %%")
    ap.add_argument("--png", default="", help="save the fit plot here")
    args = ap.parse_args()

    points = [steady_point(load_csv(p)) for p in args.csv]
    ud = np.array([p["ud"] for p in points])
    ia = np.array([p["ia"] for p in points])
    if np.unique(ud).size < 3:
        ap.error("need at least three different voltages")
    rs, dv, res = fit_rs(ud, ia)

    print("   ud      ia      ib      ic   sum/mA  drift/mA  resid/mA  ud/ia   vbus")
    for p, r in zip(points, res):
        print(f"{p['ud']:5.2f}  {p['ia']:6.4f} {p['ib']:7.4f} {p['ic']:7.4f}  {1e3 * (p['ia'] + p['ib'] + p['ic']):6.1f}"
              f"  {1e3 * p['drift']:7.1f}  {1e3 * r:8.1f}  {p['ud'] / p['ia']:5.3f}  {p['vbus']:6.3f}")
    print(f"Rs = {rs:.3f} ohm, dV = {dv:.3f} V, max |resid| = {1e3 * np.abs(res).max():.1f} mA")
    if args.ref:
        dev = 100.0 * (rs / args.ref - 1.0)
        print(f"vs {args.ref:.2f} ohm: {dev:+.1f} % -> {'PASS' if abs(dev) <= 10.0 else 'FAIL'} (+-10 %)")
    if args.png:
        plot(points, rs, dv, args.png)
        print("saved", os.path.abspath(args.png))


if __name__ == "__main__":
    main()
