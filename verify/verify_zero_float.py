#!/usr/bin/env python3
"""Zero-float exact rational-interval and algebraic certificate verifier for:
Disproof of the Allen-Meyer Achievable-Negativity Conjecture in All Dimensions D >= 3
and Exact Asymptotics of Generalized-W Monogamy.

AST policy: (0 float literals, 0 float/math-float calls, 0 float-library imports).
Uses only Python integers, math.isqrt, and fractions.Fraction.
"""

from fractions import Fraction
from math import isqrt
import hashlib
import json
import os
import sys



def frac_to_sci(x: Fraction, sig_digits: int = 7) -> str:
    """Format a positive Fraction in scientific notation with `sig_digits` significant digits (pure int)."""
    assert x > 0
    num, den = x.numerator, x.denominator
    e = 0
    while num < den:
        num *= 10
        e -= 1
    while num >= 10 * den:
        den *= 10
        e += 1
    scale = 10 ** (sig_digits - 1)
    q = (num * scale * 2 + den) // (2 * den)
    if q >= 10 * scale:
        q //= 10
        e += 1
    s = str(q).zfill(sig_digits)
    return f"{s[0]}.{s[1:]}e{e:+d}"


def isqrt_interval(x: Fraction, bits: int = 120) -> tuple[Fraction, Fraction]:
    """Return exact rational interval (lo, hi) with lo <= sqrt(x) <= hi, x >= 0."""
    if x < 0:
        raise ValueError(f"sqrt of negative Fraction: {x}")
    if x == 0:
        z = Fraction(0)
        return (z, z)
    scale = 1 << bits
    num = x.numerator * x.denominator * (scale * scale)
    r = isqrt(num)
    den = x.denominator * scale
    lo = Fraction(r, den)
    hi = lo if r * r == num else Fraction(r + 1, den)
    assert lo * lo <= x <= hi * hi
    return (lo, hi)


def iv_add(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return (a[0] + b[0], a[1] + b[1])


def iv_sub(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return (a[0] - b[1], a[1] - b[0])


def iv_mul_nonneg(a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    assert a[0] >= 0 and b[0] >= 0
    return (a[0] * b[0], a[1] * b[1])


def iv_scale(c: Fraction, a: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    if c >= 0:
        return (c * a[0], c * a[1])
    return (c * a[1], c * a[0])


def iv_sqrt(a: tuple[Fraction, Fraction], bits: int = 120) -> tuple[Fraction, Fraction]:
    assert a[0] >= 0
    lo, _ = isqrt_interval(a[0], bits)
    _, hi = isqrt_interval(a[1], bits)
    return (lo, hi)


def iv_const(c: Fraction) -> tuple[Fraction, Fraction]:
    return (c, c)


def frac_to_dec(x: Fraction, digits: int = 12, mode: str = "nearest") -> str:
    """Format a Fraction to fixed decimal places via exact integer arithmetic (no floats).
    mode in {'nearest', 'floor', 'ceil'}.
    """
    scale = 10 ** digits
    num = x.numerator * scale
    den = x.denominator
    if mode == "floor":
        q = num // den
    elif mode == "ceil":
        q = -((-num) // den)
    else:
        neg = num < 0
        anum = -num if neg else num
        q0, rem = divmod(anum, den)
        if 2 * rem >= den:
            q0 += 1
        q = -q0 if neg else q0
    neg_out = q < 0
    aq = -q if neg_out else q
    ip, fp = divmod(aq, scale)
    sign = "-" if neg_out else ""
    return f"{sign}{ip}.{fp:0{digits}d}"


def verify_theorem1_identities() -> dict:
    samples_1a = [
        (Fraction(1, 10), Fraction(1, 5), Fraction(1, 20), Fraction(1, 2)),
        (Fraction(1, 7), Fraction(2, 9), Fraction(1, 11), Fraction(3, 5)),
        (Fraction(3, 100), Fraction(7, 100), Fraction(1, 50), Fraction(2, 3)),
        (Fraction(1, 4), Fraction(1, 8), Fraction(1, 16), Fraction(7, 16)),
    ]
    for x, y, c2, d2 in samples_1a:
        s = x + y + c2
        assert d2 >= s
        for mu in [Fraction(1, 13), Fraction(1, 5), Fraction(3, 7)]:
            dq_dx = (y - d2) * mu - d2 * (s - y)
            dq_dy = x * (mu + d2)
            lhs = (-dq_dx) - dq_dy
            rhs = d2 * c2 + (d2 - x - y) * mu
            assert lhs == rhs and lhs > 0
            q_val = mu**3 + s * mu**2 + x * (y - d2) * mu - x * d2 * (x + c2)
            poly_id = (mu + x + c2) * (mu**2 + y * mu - (x + c2) * d2) + c2 * (mu * (d2 - y) + (x + c2) * d2)
            assert q_val == poly_id

    for x in [Fraction(0), Fraction(1, 10), Fraction(1, 3), Fraction(3, 5)]:
        for y in [Fraction(0), Fraction(1, 7), Fraction(1, 4), Fraction(2, 5)]:
            if x + y > 1:
                continue
            z = Fraction(1) - x - y
            for u in [Fraction(0), Fraction(1, 5), Fraction(1, 2), Fraction(4, 5), Fraction(1)]:
                w = (x + z / 2) * u
                q_sc = w**3 + w**2 + x * (y - u**2) * w - x * u**2 * (x + z)
                sos = (u**2 * z**2 / 4) * (1 + u * (x + z / 2)) + u * (1 - u**2) * x * y * (x + z / 2)
                assert q_sc == sos and sos >= 0

    for f in [Fraction(0), Fraction(1, 5), Fraction(1, 2), Fraction(7, 8), Fraction(1)]:
        for s in [Fraction(1, 10), Fraction(1, 3), Fraction(1, 2)]:
            for r in [Fraction(1, 12), Fraction(1, 3), Fraction(2, 3)]:
                lhs = (f * s + 2 * (1 - f) * r) ** 2 - (f**2 * s**2 + 4 * (1 - f) * r**2)
                rhs = 4 * f * (1 - f) * r * (s - r)
                assert lhs == rhs

    return {"status": "PASS", "checked_identities": 4}


def am_nABC_iv(D: int, s: Fraction, bits: int = 120) -> tuple[Fraction, Fraction]:
    d2 = Fraction(1) - Fraction(D - 1) * s
    assert d2 >= 0
    rt = isqrt_interval(s * d2, bits)
    c1 = Fraction((D - 1) * (D - 2)) * s
    c2 = Fraction(2 * (D - 1))
    return (c1 + c2 * rt[0], c1 + c2 * rt[1])


def am_certified_nAC_interval(
    D: int,
    nAB_iv: tuple[Fraction, Fraction],
    nABC_iv: tuple[Fraction, Fraction],
    bits: int = 120,
    iters: int = 95,
) -> tuple[Fraction, Fraction]:
    lo, hi = Fraction(0), Fraction(1, D)
    for _ in range(iters):
        mid = (lo + hi) / 2
        val = am_nABC_iv(D, mid, bits)
        if val[1] <= nABC_iv[0]:
            lo = mid
        else:
            hi = mid
    s_lo = lo

    lo, hi = Fraction(0), Fraction(1, D)
    for _ in range(iters):
        mid = (lo + hi) / 2
        val = am_nABC_iv(D, mid, bits)
        if val[0] >= nABC_iv[1]:
            hi = mid
        else:
            lo = mid
    s_hi = hi
    assert am_nABC_iv(D, s_lo, bits)[1] <= nABC_iv[0]
    assert am_nABC_iv(D, s_hi, bits)[0] >= nABC_iv[1]

    s_iv = (s_lo, s_hi)
    d2_iv = (Fraction(1) - Fraction(D - 1) * s_hi, Fraction(1) - Fraction(D - 1) * s_lo)
    assert d2_iv[0] >= 0

    def nAB_box(f: Fraction) -> tuple[Fraction, Fraction]:
        a2 = iv_scale(Fraction(1) - f, s_iv)
        b2 = iv_scale(f, s_iv)
        rad = iv_add(iv_mul_nonneg(a2, a2), iv_scale(Fraction(4), iv_mul_nonneg(b2, d2_iv)))
        rt = iv_sqrt(rad, bits)
        term1 = iv_scale(Fraction((D - 1) * (D - 2)), b2)
        term2 = iv_scale(Fraction(D - 1), iv_sub(rt, a2))
        return iv_add(term1, term2)

    def nAC_box(f: Fraction) -> tuple[Fraction, Fraction]:
        a2 = iv_scale(Fraction(1) - f, s_iv)
        b2 = iv_scale(f, s_iv)
        rad = iv_add(iv_mul_nonneg(b2, b2), iv_scale(Fraction(4), iv_mul_nonneg(a2, d2_iv)))
        rt = iv_sqrt(rad, bits)
        term1 = iv_scale(Fraction((D - 1) * (D - 2)), a2)
        term2 = iv_scale(Fraction(D - 1), iv_sub(rt, b2))
        return iv_add(term1, term2)

    lo, hi = Fraction(0), Fraction(1)
    for _ in range(iters):
        mid = (lo + hi) / 2
        if nAB_box(mid)[1] <= nAB_iv[0]:
            lo = mid
        else:
            hi = mid
    f_lo = lo

    lo, hi = Fraction(0), Fraction(1)
    for _ in range(iters):
        mid = (lo + hi) / 2
        if nAB_box(mid)[0] >= nAB_iv[1]:
            hi = mid
        else:
            lo = mid
    f_hi = hi
    assert nAB_box(f_lo)[1] <= nAB_iv[0]
    assert nAB_box(f_hi)[0] >= nAB_iv[1]

    am_lo = nAC_box(f_hi)[0]
    am_hi = nAC_box(f_lo)[1]
    assert am_lo <= am_hi
    return (am_lo, am_hi)


def family_km_negs_iv(
    D: int, k: int, m: int, b2: Fraction, beta2: Fraction, alpha2: Fraction, bits: int = 120
):
    assert k + m == D - 1 and k >= 1 and m >= 1
    d2 = Fraction(1) - Fraction(k) * b2 - Fraction(m) * (beta2 + alpha2)
    assert d2 > 0
    d_iv = isqrt_interval(d2, bits)
    b_iv = isqrt_interval(b2, bits)
    beta_iv = isqrt_interval(beta2, bits)
    s_m_iv = isqrt_interval(beta2 + alpha2, bits)

    R_iv = iv_add(d_iv, iv_add(iv_scale(Fraction(k), b_iv), iv_scale(Fraction(m), s_m_iv)))
    nABC_iv = iv_sub(iv_mul_nonneg(R_iv, R_iv), iv_const(Fraction(1)))

    rtC = isqrt_interval(beta2 * beta2 + 4 * d2 * alpha2, bits)
    nAC_iv = (
        Fraction(m * (m - 1)) * alpha2 + Fraction(m) * (rtC[0] - beta2),
        Fraction(m * (m - 1)) * alpha2 + Fraction(m) * (rtC[1] - beta2),
    )

    kb_mb = iv_add(iv_scale(Fraction(k), b_iv), iv_scale(Fraction(m), beta_iv))
    t1 = iv_sub(iv_mul_nonneg(kb_mb, kb_mb), iv_const(Fraction(k) * b2 + Fraction(m) * beta2))
    t2 = iv_scale(Fraction(2 * k), iv_mul_nonneg(d_iv, b_iv))
    rtB = isqrt_interval(alpha2 * alpha2 + 4 * d2 * beta2, bits)
    t3 = (Fraction(m) * (rtB[0] - alpha2), Fraction(m) * (rtB[1] - alpha2))
    nAB_iv = iv_add(t1, iv_add(t2, t3))
    return nAC_iv, nAB_iv, nABC_iv


def verify_theorem2_witnesses() -> dict:
    ratio_rows = []
    for D in [3, 4, 5, 6, 8, 10, 20, 50, 100]:
        k = D - 2
        m = 1
        b2 = Fraction(1, 4 * k)
        beta = Fraction(1, 50 * D)
        alpha = beta * beta * Fraction(1, 5)
        nAC_iv, nAB_iv, nABC_iv = family_km_negs_iv(D, k, m, b2, beta * beta, alpha * alpha, bits=150)
        am_iv = am_certified_nAC_interval(D, nAB_iv, nABC_iv, bits=150, iters=110)
        assert nAC_iv[0] > am_iv[1], f"Failed strict violation at D={D}"
        ratio_lo = nAC_iv[0] / am_iv[1]
        ratio_hi = nAC_iv[1] / am_iv[0]
        assert ratio_lo > Fraction(10), f"Expected ratio > 10 at D={D}, got {frac_to_dec(ratio_lo, 4, "floor")}"
        ratio_rows.append({
            "D": D, "k": k, "m": m,
            "b2": str(b2), "beta": str(beta), "alpha": str(alpha),
            "nABC": frac_to_dec((nABC_iv[0] + nABC_iv[1]) / 2, 10),
            "nAC": frac_to_dec((nAC_iv[0] + nAC_iv[1]) / 2, 14),
            "nAC_AM": frac_to_dec((am_iv[0] + am_iv[1]) / 2, 14),
            "nAC_sci": frac_to_sci((nAC_iv[0] + nAC_iv[1]) / 2, 7),
            "nAC_AM_sci": frac_to_sci((am_iv[0] + am_iv[1]) / 2, 7),
            "ratio_lo": frac_to_dec(ratio_lo, 6, "floor"),
            "ratio_hi": frac_to_dec(ratio_hi, 6, "ceil"),
        })

    abs_rows = []
    abs_specs = [
        (3, 1, 1, Fraction(242, 1000), Fraction(132, 10000), Fraction(215, 1000000)),
        (4, 2, 1, Fraction(161, 1000), Fraction(91, 10000), Fraction(152, 1000000)),
        (5, 2, 2, Fraction(137, 1000), Fraction(66, 10000), Fraction(61, 1000000)),
        (6, 2, 3, Fraction(123, 1000), Fraction(52, 10000), Fraction(31, 1000000)),
        (10, 4, 5, Fraction(70, 1000), Fraction(294, 100000), Fraction(117, 10000000)),
        (20, 9, 10, Fraction(337, 10000), Fraction(140, 100000), Fraction(30, 10000000)),
        (50, 24, 25, Fraction(133, 10000), Fraction(55, 100000), Fraction(49, 100000000)),
        (100, 49, 50, Fraction(664, 100000), Fraction(272, 1000000), Fraction(12, 100000000)),
    ]
    for D, k, m, b2, beta2, alpha2 in abs_specs:
        nAC_iv, nAB_iv, nABC_iv = family_km_negs_iv(D, k, m, b2, beta2, alpha2, bits=140)
        am_iv = am_certified_nAC_interval(D, nAB_iv, nABC_iv, bits=140, iters=100)
        exc_lo = nAC_iv[0] - am_iv[1]
        exc_hi = nAC_iv[1] - am_iv[0]
        assert exc_lo > Fraction(3, 1000), f"Weak abs excess at D={D}: {frac_to_dec(exc_lo, 8)}"
        ratio_lo = nAC_iv[0] / am_iv[1]
        abs_rows.append({
            "D": D, "k": k, "m": m,
            "b2": str(b2), "beta2": str(beta2), "alpha2": str(alpha2),
            "nABC": frac_to_dec((nABC_iv[0] + nABC_iv[1]) / 2, 6),
            "nAB": frac_to_dec((nAB_iv[0] + nAB_iv[1]) / 2, 6),
            "nAC": frac_to_dec((nAC_iv[0] + nAC_iv[1]) / 2, 6),
            "nAC_AM": frac_to_dec((am_iv[0] + am_iv[1]) / 2, 6),
            "excess_lo": frac_to_dec(exc_lo, 6, "floor"),
            "excess_hi": frac_to_dec(exc_hi, 6, "ceil"),
            "ratio_lo": frac_to_dec(ratio_lo, 4, "floor"),
        })

    rt13 = isqrt_interval(Fraction(13), 120)
    rt3 = isqrt_interval(Fraction(3), 120)
    lim_lo = (Fraction(845) + 30 * rt13[0] - 540 * rt3[1]) / 3600
    lim_hi = (Fraction(845) + 30 * rt13[1] - 540 * rt3[0]) / 3600
    assert lim_lo > Fraction(496, 100000), f"Expected limit > 0.00496, got {lim_lo}"
    return {
        "status": "PASS",
        "ratio_witnesses": ratio_rows,
        "abs_witnesses": abs_rows,
        "analytic_theta1_limit_lo": frac_to_dec(lim_lo, 10, "floor"),
        "analytic_theta1_limit_hi": frac_to_dec(lim_hi, 10, "ceil"),
    }


def verify_theorem3_upper_regime() -> dict:
    specs = [
        (3, 1, 1, Fraction(25, 100), Fraction(2, 100), Fraction(1, 10000)),
        (4, 2, 1, Fraction(22, 100), Fraction(1, 100), Fraction(1, 20000)),
        (5, 3, 1, Fraction(18, 100), Fraction(5, 1000), Fraction(1, 40000)),
        (10, 8, 1, Fraction(105, 1000), Fraction(1, 1000), Fraction(1, 1000000)),
    ]
    rows = []
    for D, k, m, b2, beta2, alpha2 in specs:
        nAC_iv, nAB_iv, nABC_iv = family_km_negs_iv(D, k, m, b2, beta2, alpha2, bits=140)
        assert nABC_iv[0] > Fraction(D - 2), f"Not in upper regime at D={D}: {frac_to_dec(nABC_iv[0], 6)}"
        am_iv = am_certified_nAC_interval(D, nAB_iv, nABC_iv, bits=140, iters=100)
        assert nAC_iv[0] > am_iv[1], f"Upper-regime witness failed at D={D}"
        ratio_lo = nAC_iv[0] / am_iv[1]
        rows.append({
            "D": D, "k": k, "m": m,
            "b2": str(b2), "beta2": str(beta2), "alpha2": str(alpha2),
            "nABC": frac_to_dec((nABC_iv[0] + nABC_iv[1]) / 2, 6),
            "margin_above_Dm2": frac_to_dec(nABC_iv[0] - Fraction(D - 2), 6),
            "nAC": frac_to_dec((nAC_iv[0] + nAC_iv[1]) / 2, 8),
            "nAC_AM": frac_to_dec((am_iv[0] + am_iv[1]) / 2, 8),
            "ratio_lo": frac_to_dec(ratio_lo, 4, "floor"),
        })
    return {"status": "PASS", "upper_regime_witnesses": rows}


def verify_theorem4() -> dict:
    bl_rows = []
    for D in [3, 4, 5, 10, 50, 200, 1000]:
        r1 = isqrt_interval(Fraction(8 * D - 7), 120)
        r2 = isqrt_interval(Fraction(D - 1), 120)
        exc_iv = ((r1[0] - 2 * r2[1] - 1) / 2, (r1[1] - 2 * r2[0] - 1) / 2)
        nABC_iv = (Fraction(D - 2, 2) + r2[0], Fraction(D - 2, 2) + r2[1])
        norm_exc_lo = exc_iv[0] / Fraction(D - 1)
        rel_exc_lo = exc_iv[0] / nABC_iv[1]
        scaled_lo = exc_iv[0] / r2[1]
        assert exc_iv[0] > 0
        bl_rows.append({
            "D": D,
            "nABC": frac_to_dec((nABC_iv[0] + nABC_iv[1]) / 2, 6),
            "excess": frac_to_dec((exc_iv[0] + exc_iv[1]) / 2, 6),
            "excess_over_sqrtDm1": frac_to_dec(scaled_lo, 6),
            "norm_excess_over_Dm1": frac_to_dec(norm_exc_lo, 6),
            "rel_excess": frac_to_dec(rel_exc_lo, 6),
        })

    for D in range(2, 501):
        Df = Fraction(D)
        A = Df * (Df - 1) ** 2 * (Df + 2)
        B = -(Df - 1) * (8 * Df * Df + Df - 11) / 4
        C = (8 * Df - 7) ** 2 / 64
        disc = B * B - 4 * A * C
        expected = -((Df - 1) ** 2) * (120 * Df - 121) / 16
        assert disc == expected and A > 0 and disc < 0

    for num in range(-20, 21):
        u = Fraction(num, 7)
        p64 = 561 * u**4 - 800 * u**3 + 544 * u**2 - 512 * u + 256
        sos = (561 * u**2 - 400 * u) ** 2 + 143616 * (u - 1) ** 2 + 1568 * u**2
        assert 561 * p64 == sos and sos > 0

    return {"status": "PASS", "boundary_layer_rows": bl_rows, "disc_checked_up_to_D": 500}


def isotropic_purification_iv(D: int, F: Fraction, bits: int = 120):
    assert Fraction(1, D) <= F <= Fraction(1)
    q = (Fraction(1) - F) / Fraction(D * D - 1)
    nAB = Fraction(D) * F - Fraction(1)
    D2 = Fraction(D * D)
    disc_scaled = Fraction(1) + 2 * D2 * q - D2 * (3 * D2 - 4) * q * q
    rt = isqrt_interval(disc_scaled, bits)
    c_lin = Fraction(D * (D - 2) * (D + 1)) * q - (Fraction(1) - D2 * q)
    nAC_iv = (c_lin + rt[0], c_lin + rt[1])
    tot_iv = (nAB + nAC_iv[0], nAB + nAC_iv[1])
    return nAB, nAC_iv, tot_iv


def verify_theorem5() -> dict:
    rt2 = isqrt_interval(Fraction(2), 120)
    am2_max_hi = (8 * rt2[1] - 4) / 7
    am2_max_lo = (8 * rt2[0] - 4) / 7
    nAB_2, nAC_2, tot_2 = isotropic_purification_iv(2, Fraction(21, 25), bits=120)
    assert tot_2[0] > am2_max_hi
    rt3 = isqrt_interval(Fraction(3), 120)
    opt2_iv = ((3 * rt3[0] - 1) / 4, (3 * rt3[1] - 1) / 4)
    assert opt2_iv[0] > tot_2[1]

    # Exact rational discriminant certificates proving max_{R_AM(D)}(N_AB+N_AC) < M_D < Iso(D, F_D)
    # for every finite integer D in {2, 3, ..., 10} (all D >= 11 beat D - 7/8 universally at F = 2/3).
    small_d_certs = []
    small_d_spec = [
        (2,  Fraction(21, 25), Fraction(1046, 1000)),
        (3,  Fraction(4, 5),   Fraction(2070, 1000)),
        (4,  Fraction(3, 4),   Fraction(3085, 1000)),
        (5,  Fraction(3, 4),   Fraction(4095, 1000)),
        (6,  Fraction(7, 10),  Fraction(5100, 1000)),
        (7,  Fraction(7, 10),  Fraction(6105, 1000)),
        (8,  Fraction(7, 10),  Fraction(7110, 1000)),
        (9,  Fraction(7, 10),  Fraction(8112, 1000)),
        (10, Fraction(2, 3),   Fraction(9115, 1000)),
    ]
    for D, F_cert, M_sep in small_d_spec:
        # 1) Certify max_{R_AM(D)} < M_sep via quadratic discriminant on s in [0, 1/D]
        assert M_sep > 0 and M_sep - Fraction((D - 1) * (D - 3), D) > 0
        A_q = Fraction(D * (D + 2) * (D - 1) * (D - 1))
        B_q = -2 * M_sep * (D - 1) * (D - 3) - 8 * (D - 1) * (D - 1)
        C_q = M_sep * M_sep
        disc_q = B_q * B_q - 4 * A_q * C_q
        assert A_q > 0 and disc_q < 0, f"AM upper bound failed at D={D}"
        # 2) Certify Iso(D, F_cert) > M_sep via exact interval lower bound
        _, _, tot_cert = isotropic_purification_iv(D, F_cert, bits=120)
        assert tot_cert[0] > M_sep, f"Iso lower bound failed at D={D}"
        small_d_certs.append({
            "D": D, "F": str(F_cert), "M_sep": str(M_sep),
            "am_disc_neg": True,
            "iso_sum_lo": frac_to_dec(tot_cert[0], 8, "floor"),
        })

    iso_rows = []
    for D in [2, 3, 4, 5, 10, 11, 12, 50, 200, 1000]:
        F = Fraction(21, 25) if D == 2 else (Fraction(4, 5) if D == 3 else (Fraction(3, 4) if D in (4, 5) else Fraction(2, 3)))
        nAB, nAC_iv, tot_iv = isotropic_purification_iv(D, F, bits=120)
        exc_Dm1_lo = tot_iv[0] - Fraction(D - 1)
        exc_Dm1_hi = tot_iv[1] - Fraction(D - 1)
        assert exc_Dm1_lo > 0
        if D >= 11:
            assert tot_iv[0] > Fraction(D) - Fraction(7, 8), f"Expected > D - 7/8 at D={D}"
        iso_rows.append({
            "D": D, "F": str(F),
            "nAB": frac_to_dec(nAB, 6),
            "nAC": frac_to_dec((nAC_iv[0] + nAC_iv[1]) / 2, 8),
            "sum_minus_Dm1_lo": frac_to_dec(exc_Dm1_lo, 8, "floor"),
            "sum_minus_Dm1_hi": frac_to_dec(exc_Dm1_hi, 8, "ceil"),
            "beats_D_minus_7_8": bool(tot_iv[0] > Fraction(D) - Fraction(7, 8)),
        })

    lim_iv = (Fraction(2) / rt3[1] - 1, Fraction(2) / rt3[0] - 1)
    assert lim_iv[0] > Fraction(1, 8)
    return {
        "status": "PASS",
        "am2_global_ceiling": frac_to_dec((am2_max_lo + am2_max_hi) / 2, 10),
        "iso2_rational_witness_sum": frac_to_dec((tot_2[0] + tot_2[1]) / 2, 10),
        "iso2_exact_opt_sum": frac_to_dec((opt2_iv[0] + opt2_iv[1]) / 2, 10),
        "asymptotic_limit_2_over_sqrt3_minus_1": frac_to_dec((lim_iv[0] + lim_iv[1]) / 2, 10),
        "small_d_separation_certs_D2_to_10": small_d_certs,
        "iso_rows": iso_rows,
    }


def main() -> int:
    results = {
        "theorem1": verify_theorem1_identities(),
        "theorem2": verify_theorem2_witnesses(),
        "theorem3": verify_theorem3_upper_regime(),
        "theorem4": verify_theorem4(),
        "theorem5": verify_theorem5(),
    }
    payload = json.dumps(results, indent=2, sort_keys=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifest.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(payload + "\n")
    print(f"ZERO_FLOAT_ALL_PASS | manifest={out_path} | sha256={digest[:16]}")
    print(f"  Thm 2 ratio D=3: {results['theorem2']['ratio_witnesses'][0]['ratio_lo']}x | D=100: {results['theorem2']['ratio_witnesses'][-1]['ratio_lo']}x")
    print(f"  Thm 2 abs   D=3: +{results['theorem2']['abs_witnesses'][0]['excess_lo']} | D=100: +{results['theorem2']['abs_witnesses'][-1]['excess_lo']}")
    print(f"  Thm 3 upper D=3: N0={results['theorem3']['upper_regime_witnesses'][0]['nABC']}, ratio={results['theorem3']['upper_regime_witnesses'][0]['ratio_lo']}x")
    print(f"  Thm 4 b-lay D=1000: exc={results['theorem4']['boundary_layer_rows'][-1]['excess']} (exc/sqrt(D-1)={results['theorem4']['boundary_layer_rows'][-1]['excess_over_sqrtDm1']})")
    print(f"  Thm 5 D=2: iso_opt={results['theorem5']['iso2_exact_opt_sum']} > am2={results['theorem5']['am2_global_ceiling']} | lim={results['theorem5']['asymptotic_limit_2_over_sqrt3_minus_1']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
