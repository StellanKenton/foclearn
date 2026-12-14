"""S0 任务 ⑤：板子上 C 版 focmath 的占空比与 Python 版对比，并收集耗时。

固件的 console 命令（App/User/app/motorlib/focdebug.c）：
    foc vec    固定向量经 invPark + svpwm，输入和占空比都以 float 原始位（hex）打印
    foc bench  DWT 测 sinf + cosf、invPark + svpwm 的耗时

两种用法：
    # 1. 直接连板子：后台起 JLinkExe，经 RTT telnet（19021）发命令并读回
    .venv/bin/python sim/check_board.py --jlink [--ip <J-Link 远程服务器地址>]
    # 2. 解析已保存的 RTT 日志（JLinkRTTViewer / RTTClient 里复制出来的文本）
    .venv/bin/python sim/check_board.py --log rtt.txt

要求：每个分量 |C − Python| < 1e-5。
"""

from __future__ import annotations

import argparse
import re
import socket
import struct
import subprocess
import sys
import time
from typing import Dict, List, Tuple

try:
    from .focmath import inv_park, svpwm
except ImportError:
    from focmath import inv_park, svpwm

TOL = 1e-5
RTT_PORT = 19021
DEVICE = "STM32G431CB"

_RE_IN = re.compile(r"I/foc: v(\d+) in ((?:[0-9a-f]{8} ?){4})")
_RE_OUT = re.compile(r"I/foc: v(\d+) out ((?:[0-9a-f]{8} ?){3})")
_RE_BENCH = re.compile(r"I/foc: (bench:.*|sinf\+cosf.*|invPark\+svpwm.*)")


def _bits_to_floats(text: str) -> List[float]:
    return [struct.unpack("<f", struct.pack("<I", int(h, 16)))[0] for h in text.split()]


def check_log(text: str) -> bool:
    inputs: Dict[int, List[float]] = {}
    outputs: Dict[int, List[float]] = {}
    for m in _RE_IN.finditer(text):
        inputs[int(m.group(1))] = _bits_to_floats(m.group(2))
    for m in _RE_OUT.finditer(text):
        outputs[int(m.group(1))] = _bits_to_floats(m.group(2))

    bench = [m.group(1).strip() for m in _RE_BENCH.finditer(text)]
    if bench:
        print("耗时（foc bench）：")
        for line in bench:
            print(f"    {line}")

    idx = sorted(set(inputs) & set(outputs))
    if not idx:
        print("日志里没有找到 'foc vec' 的输出（I/foc: v<i> in / out）")
        return False

    print(f"占空比对比（foc vec，{len(idx)} 组）：")
    print("     θ(rad)    ud     uq    vdc |  C: da       db       dc      | max|C−Py|")
    worst = 0.0
    for i in idx:
        theta, ud, uq, vdc = inputs[i]
        py = svpwm(*inv_park(ud, uq, theta), vdc)
        c = outputs[i]
        err = max(abs(a - b) for a, b in zip(c, py))
        worst = max(worst, err)
        print(f"v{i}  {theta:7.4f} {ud:6.2f} {uq:6.2f} {vdc:6.2f} | "
              f"{c[0]:.6f} {c[1]:.6f} {c[2]:.6f} | {err:.2e}")
    ok = worst < TOL
    print(f"最大误差 {worst:.3e}（要求 < {TOL:g}）：{'通过' if ok else '未通过'}")
    return ok


def capture_jlink(ip: str | None, commands: Tuple[str, ...], wait_s: float) -> str:
    """后台起 JLinkExe 连上 MCU，经 RTT telnet 发命令，返回收到的文本。"""
    args = ["JLinkExe", "-device", DEVICE, "-if", "SWD", "-speed", "4000",
            "-autoconnect", "1", "-NoGui", "1"]
    if ip:
        args[1:1] = ["-ip", ip]
    jlink = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
    try:
        sock = None
        deadline = time.monotonic() + 10.0
        while sock is None:
            if jlink.poll() is not None:
                raise RuntimeError("JLinkExe 已退出：\n" + (jlink.stdout.read() if jlink.stdout else ""))
            try:
                sock = socket.create_connection(("127.0.0.1", RTT_PORT), timeout=1.0)
            except OSError:
                if time.monotonic() > deadline:
                    raise RuntimeError("10 s 内连不上 RTT telnet 端口 19021")
                time.sleep(0.3)
        sock.settimeout(0.2)
        chunks: List[bytes] = []

        def drain(seconds: float) -> None:
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                try:
                    data = sock.recv(4096)
                    if data:
                        chunks.append(data)
                except socket.timeout:
                    pass

        # J-Link 找到 RTT 控制块要几秒，之前发的命令会丢：等到第一行日志再发
        deadline = time.monotonic() + 15.0
        while b"I/" not in b"".join(chunks):
            if time.monotonic() > deadline:
                raise RuntimeError("15 s 内没有收到 RTT 日志")
            drain(0.5)
        for cmd in commands:
            sock.sendall((cmd + "\n").encode())
            drain(wait_s)
        sock.close()
        return b"".join(chunks).decode(errors="replace")
    finally:
        if jlink.stdin:
            try:
                jlink.stdin.write("exit\n")
                jlink.stdin.flush()
            except OSError:
                pass
        try:
            jlink.wait(timeout=5)
        except subprocess.TimeoutExpired:
            jlink.kill()


def main() -> None:
    ap = argparse.ArgumentParser(description="板上 focmath 与 Python 对比")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--log", help="RTT 日志文本文件，'-' 表示 stdin")
    src.add_argument("--jlink", action="store_true", help="用 JLinkExe 直接连板子")
    ap.add_argument("--ip", help="J-Link 远程服务器地址（JLinkRemoteServer）")
    ap.add_argument("--save", help="把收到的 RTT 文本另存到这个文件")
    args = ap.parse_args()

    if args.jlink:
        text = capture_jlink(args.ip, ("foc bench", "foc vec"), 2.0)
    elif args.log == "-":
        text = sys.stdin.read()
    else:
        with open(args.log, encoding="utf-8", errors="replace") as f:
            text = f.read()
    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            f.write(text)
    raise SystemExit(0 if check_log(text) else 1)


if __name__ == "__main__":
    main()
