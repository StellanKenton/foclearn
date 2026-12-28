import math
from typing import Tuple

_SQRT3 = math.sqrt(3.0)
_INV_SQRT3 = 1.0 / _SQRT3
_SQRT3_OVER_2 = _SQRT3 * 0.5

def clarke(ia: float, ib: float) -> Tuple[float, float]:
    # 等幅值 Clarke 变换（两相式，默认三相电流平衡 ia + ib + ic = 0）。
    # i_alpha = ia
    # i_beta  = (ia + 2 * ib) / sqrt(3)
    
    i_alpha = ia
    i_beta = (ia + 2.0 * ib) * _INV_SQRT3
    return i_alpha, i_beta

def clarke3(ia: float, ib: float, ic: float) -> Tuple[float, float]:
    # 等幅值 Clarke 变换（三相式）。三相共有的零点偏移会抵消。
    # i_alpha = (2 * ia - ib - ic) / 3
    # i_beta  = (ib - ic) / sqrt(3)
    return (2.0 * ia - ib - ic) / 3.0, (ib - ic) * _INV_SQRT3

def inv_clarke(u_alpha: float, u_beta: float) -> Tuple[float, float, float]:
    # 等幅值逆 Clarke 变换。
    # ua = u_alpha
    # ub = -0.5 * u_alpha + (sqrt(3) / 2) * u_beta
    # uc = -0.5 * u_alpha - (sqrt(3) / 2) * u_beta
    
    ua = u_alpha
    ub = -0.5 * u_alpha + _SQRT3_OVER_2 * u_beta
    uc = -0.5 * u_alpha - _SQRT3_OVER_2 * u_beta
    return ua, ub, uc

def park(i_alpha: float, i_beta: float, theta: float) -> Tuple[float, float]:

    # Park 变换（theta 为电角度，单位：弧度）。
    # id =  i_alpha * cos(theta) + i_beta * sin(theta)
    # iq = -i_alpha * sin(theta) + i_beta * cos(theta)

    c = math.cos(theta)
    s = math.sin(theta)
    i_d = i_alpha * c + i_beta * s
    i_q = -i_alpha * s + i_beta * c
    return i_d, i_q

def inv_park(ud: float, uq: float, theta: float) -> Tuple[float, float]:
    # 逆 Park 变换（theta 为电角度，单位：弧度）。
    # u_alpha = ud * cos(theta) - uq * sin(theta)
    # u_beta  = ud * sin(theta) + uq * cos(theta)

    mcos = math.cos(theta)
    msin = math.sin(theta)
    u_alpha = ud * mcos - uq * msin
    u_beta = ud * msin + uq * mcos
    return u_alpha, u_beta

def svpwm(u_alpha: float, u_beta: float, vdc: float) -> Tuple[float, float, float]:
    # 基于零序分量注入法（中点平移 / Min-Max 注入）的 SVPWM。
    # 输入 (u_alpha, u_beta) 与母线电压 vdc，返回三相 0~1 占空比 (da, db, dc)。
    # 在线性调制区（sqrt(u_alpha^2 + u_beta^2) <= vdc / sqrt(3)）内，
    # 与标准七段式 SVPWM 数学完全等价。

    ua, ub, uc = inv_clarke(u_alpha, u_beta)

    # 零序分量：u0 = -0.5 * (max(ua, ub, uc) + min(ua, ub, uc))
    u_max = max(ua, ub, uc)
    u_min = min(ua, ub, uc)
    u0 = -0.5 * (u_max + u_min)

    inv_vdc = 1.0 / vdc
    da = (ua + u0) * inv_vdc + 0.5
    db = (ub + u0) * inv_vdc + 0.5
    dc = (uc + u0) * inv_vdc + 0.5

    # 限幅到 [0.0, 1.0]
    da = min(1.0, max(0.0, da))
    db = min(1.0, max(0.0, db))
    dc = min(1.0, max(0.0, dc))
    return da, db, dc

def _self_test() -> None:
    """基本数值一致性自检。"""
    vdc = 24.0
    u_max_linear = vdc / _SQRT3

    # 1. Clarke / Inv-Clarke 往返校验
    for deg in range(0, 360, 15):
        rad = math.radians(deg)
        ia = 10.0 * math.cos(rad)
        ib = 10.0 * math.cos(rad - 2.0 * math.pi / 3.0)
        ic = 10.0 * math.cos(rad + 2.0 * math.pi / 3.0)

        i_alpha, i_beta = clarke(ia, ib)
        ra, rb, rc = inv_clarke(i_alpha, i_beta)
        assert math.isclose(ra, ia, abs_tol=1e-9)
        assert math.isclose(rb, ib, abs_tol=1e-9)
        assert math.isclose(rc, ic, abs_tol=1e-9)

        # 2. Park / Inv-Park 往返校验
        i_d, i_q = park(i_alpha, i_beta, rad)
        assert math.isclose(i_d, 10.0, abs_tol=1e-9)
        assert math.isclose(i_q, 0.0, abs_tol=1e-9)

        r_alpha, r_beta = inv_park(i_d, i_q, rad)
        assert math.isclose(r_alpha, i_alpha, abs_tol=1e-9)
        assert math.isclose(r_beta, i_beta, abs_tol=1e-9)

        # 3. SVPWM 线电压还原与占空比范围校验（满幅值线性调制圆）
        u_alpha, u_beta = inv_park(0.0, u_max_linear, rad)
        ua, ub, uc = inv_clarke(u_alpha, u_beta)
        da, db, dc = svpwm(u_alpha, u_beta, vdc)

        assert 0.0 <= da <= 1.0
        assert 0.0 <= db <= 1.0
        assert 0.0 <= dc <= 1.0
        assert math.isclose((da - db) * vdc, ua - ub, abs_tol=1e-9)
        assert math.isclose((db - dc) * vdc, ub - uc, abs_tol=1e-9)
        assert math.isclose((dc - da) * vdc, uc - ua, abs_tol=1e-9)

    # 零矢量校验
    assert svpwm(0.0, 0.0, vdc) == (0.5, 0.5, 0.5)

    # 4. 题目自检：电流超前 90°（ia = cos(θ + 90°)），θ 扫 0 → 4π，应得 id ≈ 0、iq ≈ 1
    n = 720
    for k in range(n + 1):
        theta = 4.0 * math.pi * k / n
        ia = math.cos(theta + math.pi / 2.0)
        ib = math.cos(theta + math.pi / 2.0 - 2.0 * math.pi / 3.0)
        i_d, i_q = park(*clarke(ia, ib), theta)
        assert abs(i_d) < 1e-9, (theta, i_d)
        assert abs(i_q - 1.0) < 1e-9, (theta, i_q)

    print("所有自检通过！(clarke / inv_clarke / park / inv_park / svpwm)")


if __name__ == "__main__":
    _self_test()