#!/usr/bin/env python3
"""60-digit mpmath and dense numpy.linalg.eigvalsh cross-checker for all five theorems."""

from __future__ import annotations

import json
import os
import sys

import mpmath as mp
import numpy as np

mp.mp.dps = 60

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZF_MANIFEST = os.path.join(ROOT, "verify", "manifest.json")
HP_MANIFEST = os.path.join(ROOT, "verify", "hp_manifest.json")


def partial_transpose_A(rho: np.ndarray, dA: int, dB: int) -> np.ndarray:
    t = rho.reshape(dA, dB, dA, dB)
    return np.transpose(t, (2, 1, 0, 3)).reshape(dA * dB, dA * dB)


def dense_negativity(rho: np.ndarray, dA: int, dB: int) -> float:
    eigs = np.linalg.eigvalsh(partial_transpose_A(rho, dA, dB))
    return float(2.0 * np.sum(np.maximum(0.0, -eigs)))


def am_upper_branch(D: int, N0: mp.mpf) -> tuple[mp.mpf, mp.mpf]:
    R = mp.sqrt(N0 + 1)
    d0 = (R + mp.sqrt((D - 1) * (D - R * R))) / D
    sq_s0 = (R - d0) / (D - 1)
    return sq_s0 * sq_s0, d0


def am_nAC_of_nAB(D: int, N0: mp.mpf, nAB: mp.mpf) -> mp.mpf:
    s0, d0 = am_upper_branch(D, N0)
    d02 = d0 * d0
    lo, hi = mp.mpf(0), mp.mpf(1)
    for _ in range(210):
        mid = (lo + hi) / 2
        val = (D - 1) * (D - 2) * mid * s0 + (D - 1) * (mp.sqrt((1 - mid) ** 2 * s0 * s0 + 4 * mid * s0 * d02) - (1 - mid) * s0)
        if val < nAB:
            lo = mid
        else:
            hi = mid
    f = (lo + hi) / 2
    return (D - 1) * (D - 2) * (1 - f) * s0 + (D - 1) * (mp.sqrt(f * f * s0 * s0 + 4 * (1 - f) * s0 * d02) - f * s0)


def s_am_slope(D: int, N0: mp.mpf) -> mp.mpf:
    s0, d0 = am_upper_branch(D, N0)
    return (D - 2 + 2 * d0 * d0 / s0) / (D - 1 + d0 / mp.sqrt(s0))


def s_max_2block(D: int, N0: mp.mpf, t: mp.mpf) -> mp.mpf:
    R = mp.sqrt(N0 + 1)
    U = R - t
    V = 1 - t * t
    rad = (D - 2) * ((D - 1) * V - U * U)
    if rad < 0:
        return mp.mpf(-1)
    d = (U + mp.sqrt(rad)) / (D - 1)
    b = (U - d) / (D - 2)
    if b <= 0 or d <= 0:
        return mp.mpf(-1)
    a11 = ((D - 3) * b + 2 * d * d / b) / R
    a22 = (2 * d * d / t) / R
    a12 = mp.sqrt((D - 2) * b * t) / R
    tr = a11 + a22
    det = a11 * a22 - a12 * a12
    return (tr + mp.sqrt(tr * tr - 4 * det)) / 2


def compute_nstar_2block(D: int) -> mp.mpf:
    if D == 3:
        def f2_at_b0(N0: mp.mpf) -> mp.mpf:
            R = mp.sqrt(N0 + 1)
            d0 = (R + mp.sqrt(2 * (3 - R * R))) / 3
            b0 = (R - d0) / 2
            h = mp.mpf("1e-12")
            f0 = s_am_slope(3, N0)
            return (s_max_2block(3, N0, b0 + h) + s_max_2block(3, N0, b0 - h) - 2 * f0) / (h * h)

        lo, hi = mp.mpf("1.870"), mp.mpf("1.873")
        for _ in range(90):
            mid = (lo + hi) / 2
            if f2_at_b0(mid) > 0:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    phi = (mp.sqrt(5) - 1) / 2

    def peak_gap(N0: mp.mpf) -> mp.mpf:
        R = mp.sqrt(N0 + 1)
        disc = (D - 1) * (D - R * R)
        t_lo = (R - mp.sqrt(disc)) / D
        b0 = (R - (R + mp.sqrt(disc)) / D) / (D - 1)
        sam = s_am_slope(D, N0)
        Ngrid = 300
        ts = [t_lo + (b0 - t_lo) * i / Ngrid for i in range(1, Ngrid)]
        fs = [s_max_2block(D, N0, tv) - sam for tv in ts]
        cands = [i for i in range(1, len(ts) - 1) if fs[i] >= fs[i - 1] and fs[i] >= fs[i + 1]]
        if not cands:
            cands = [len(ts) - 2]
        best_v = mp.mpf(-1e9)
        for idx in cands:
            a, b = ts[idx - 1], ts[idx + 1]
            c = b - phi * (b - a)
            dp = a + phi * (b - a)
            fc = s_max_2block(D, N0, c) - sam
            fd = s_max_2block(D, N0, dp) - sam
            for _ in range(95):
                if fc < fd:
                    a = c; c = dp; fc = fd; dp = a + phi * (b - a); fd = s_max_2block(D, N0, dp) - sam
                else:
                    b = dp; dp = c; fd = fc; c = b - phi * (b - a); fc = s_max_2block(D, N0, c) - sam
            vopt = s_max_2block(D, N0, (a + b) / 2) - sam
            if vopt > best_v:
                best_v = vopt
        return best_v

    lo = mp.mpf(D - 2) + mp.mpf("0.01")
    hi = mp.mpf(D - 1) - mp.mpf("1e-6")
    for _ in range(60):
        mid = (lo + hi) / 2
        if peak_gap(mid) > 0:
            lo = mid
        else:
            hi = mid
    assert peak_gap(lo - mp.mpf("1e-6")) > 0
    assert peak_gap(hi + mp.mpf("1e-6")) < 0
    return (lo + hi) / 2


def main() -> int:
    with open(ZF_MANIFEST, "r", encoding="utf-8") as fh:
        zf = json.load(fh)

    for row in zf["theorem2"]["ratio_witnesses"]:
        D, k, m = row["D"], row["k"], row["m"]
        b2 = mp.mpf(row["b2"].split("/")[0]) / mp.mpf(row["b2"].split("/")[1])
        beta = mp.mpf(row["beta"].split("/")[0]) / mp.mpf(row["beta"].split("/")[1])
        alpha = mp.mpf(row["alpha"].split("/")[0]) / mp.mpf(row["alpha"].split("/")[1])
        d2 = 1 - k * b2 - m * (beta * beta + alpha * alpha)
        d = mp.sqrt(d2)
        b = mp.sqrt(b2)
        nABC = (d + k * b + m * mp.sqrt(beta * beta + alpha * alpha)) ** 2 - 1
        nAC = m * (m - 1) * alpha * alpha + m * (mp.sqrt(beta ** 4 + 4 * d2 * alpha * alpha) - beta * beta)
        nAB = (k * b + m * beta) ** 2 - k * b2 - m * beta * beta + 2 * k * d * b + m * (mp.sqrt(alpha ** 4 + 4 * d2 * beta * beta) - alpha * alpha)
        nAC_am = am_nAC_of_nAB(D, nABC, nAB)
        ratio = nAC / nAC_am
        assert mp.mpf(row["ratio_lo"]) <= ratio <= mp.mpf(row["ratio_hi"])

    min_analytic_exc = mp.mpf(1)
    for D in range(5, 101):
        n = D - 1
        m = D // 2
        k = n - m
        b = mp.mpf(5) / (6 * mp.sqrt(n))
        beta = mp.mpf(1) / (6 * mp.sqrt(n))
        alpha = mp.mpf(1) / (30 * n)
        d2 = 1 - k * b * b - m * (beta * beta + alpha * alpha)
        d = mp.sqrt(d2)
        nABC = (d + k * b + m * mp.sqrt(beta * beta + alpha * alpha)) ** 2 - 1
        nAC = m * (m - 1) * alpha * alpha + m * (mp.sqrt(beta ** 4 + 4 * d2 * alpha * alpha) - beta * beta)
        nAB = (k * b + m * beta) ** 2 - k * b * b - m * beta * beta + 2 * k * d * b + m * (mp.sqrt(alpha ** 4 + 4 * d2 * beta * beta) - alpha * alpha)
        exc = nAC - am_nAC_of_nAB(D, nABC, nAB)
        if exc < min_analytic_exc:
            min_analytic_exc = exc
    assert min_analytic_exc > mp.mpf("0.0038")

    max_err_thm2 = 0.0
    for D in [3, 4, 5, 6]:
        k = D - 2
        m = 1
        b = 0.3 / np.sqrt(k)
        beta = 0.15
        alpha = 0.08
        d = np.sqrt(1.0 - k * b * b - m * (beta * beta + alpha * alpha))
        psi = np.zeros((D, D, D), dtype=np.float64)
        psi[0, 0, 0] = d
        for j in range(1, k + 1):
            psi[j, j, 0] = b
        for j in range(k + 1, D):
            psi[j, j, 0] = beta
            psi[j, 0, j] = alpha
        rhoAB = np.einsum("ijk,mnk->ijmn", psi, psi).reshape(D * D, D * D)
        rhoAC = np.einsum("ijk,ljn->ikln", psi, psi).reshape(D * D, D * D)
        nAB_d = dense_negativity(rhoAB, D, D)
        nAC_d = dense_negativity(rhoAC, D, D)
        nAB_f = (k * b + m * beta) ** 2 - k * b * b - m * beta * beta + 2 * k * d * b + m * (np.sqrt(alpha ** 4 + 4 * d * d * beta * beta) - alpha * alpha)
        nAC_f = m * (m - 1) * alpha * alpha + m * (np.sqrt(beta ** 4 + 4 * d * d * alpha * alpha) - beta * beta)
        max_err_thm2 = max(max_err_thm2, abs(nAB_d - nAB_f), abs(nAC_d - nAC_f))
    assert max_err_thm2 < 1e-13

    max_err_thm5 = 0.0
    for D in [2, 3, 4]:
        for F in [0.65, 0.80]:
            q = (1.0 - F) / (D * D - 1)
            a0 = np.sqrt(F) - np.sqrt(q)
            b0 = D * np.sqrt(q)
            psi = np.zeros((D, D, D, D), dtype=np.float64)
            for i in range(D):
                for j in range(D):
                    psi[i, i, j, j] += a0 / D
                    psi[i, j, i, j] += b0 / D
            rhoAC = np.einsum("abcd,ebfg->acdefg", psi, psi).reshape(D ** 3, D ** 3)
            nAC_d = dense_negativity(rhoAC, D, D * D)
            nAC_f = D * (D - 2) * (D + 1) * q + np.sqrt(1 + 2 * D * D * q - D * D * (3 * D * D - 4) * q * q) - (1 - D * D * q)
            max_err_thm5 = max(max_err_thm5, abs(nAC_d - nAC_f))
    assert max_err_thm5 < 1e-13

    nstar_rows = []
    for D in [3, 4, 5, 6, 10]:
        ns = compute_nstar_2block(D)
        sam_dm2 = s_am_slope(D, mp.mpf(D - 2))
        nstar_rows.append({
            "D": D,
            "N_star": f"{float(ns):.6f}",
            "N_star_12": mp.nstr(ns, 12),
            "excess_above_Dm2": f"{float(ns - (D - 2)):.6f}",
            "S_AM_at_Dm2": f"{float(sam_dm2):.6f}",
        })

    sum_rows = []
    for D in [2, 3, 4, 5, 10, 50, 200, 1000]:
        am_exc = mp.mpf(D - 1) / (4 * D + 3 + 4 * mp.sqrt(D * (D + 2)))
        F_opt = 1 - mp.mpf(D * D - 1) / (D * (3 * D + 2 * mp.sqrt(3)))
        iso_exc = mp.mpf(D - 1) / ((3 + 2 * mp.sqrt(3)) * D + 4 + 2 * mp.sqrt(3))
        gap = iso_exc - am_exc
        assert gap > 0
        q_opt = (1 - F_opt) / (D * D - 1)
        val_check = (D * F_opt - 1) + D * (D - 2) * (D + 1) * q_opt + mp.sqrt(1 + 2 * D * D * q_opt - D * D * (3 * D * D - 4) * q_opt * q_opt) - (1 - D * D * q_opt) - (D - 1)
        assert abs(val_check - iso_exc) < mp.mpf("1e-50")
        sum_rows.append({
            "D": D,
            "am_max_minus_Dm1": mp.nstr(am_exc, 12),
            "am_max_minus_Dm1_6": f"{float(am_exc):.6f}",
            "iso_opt_F_6": f"{float(F_opt):.6f}",
            "iso_max_minus_Dm1": mp.nstr(iso_exc, 12),
            "iso_max_minus_Dm1_6": f"{float(iso_exc):.6f}",
            "iso_gap_over_am_6": f"{float(gap):.6f}",
        })

    out = {
        "status": "HP_ALL_PASS",
        "dps": 60,
        "dense_cross_checks": {
            "max_err_thm2_dense": f"{max_err_thm2:.2e}",
            "max_err_thm5_dense": f"{max_err_thm5:.2e}",
        },
        "analytic_theta1_min_excess_D5_100": f"{float(min_analytic_exc):.6f}",
        "theorem3_nstar_thresholds": nstar_rows,
        "theorem4_5_sum_maxima": sum_rows,
        "constants": {
            "sqrt2_minus_1": mp.nstr(mp.sqrt(2) - 1, 15),
            "two_over_sqrt3_minus_1": mp.nstr(2 / mp.sqrt(3) - 1, 15),
            "am2_max_sum": mp.nstr((8 * mp.sqrt(2) - 4) / 7, 15),
            "iso2_max_sum": mp.nstr((3 * mp.sqrt(3) - 1) / 4, 15),
            "iso2_opt_F": mp.nstr((5 + mp.sqrt(3)) / 8, 15),
            "theta1_analytic_limit": mp.nstr((845 + 30 * mp.sqrt(13) - 540 * mp.sqrt(3)) / 3600, 15),
        },
    }
    with open(HP_MANIFEST, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"HP_ALL_PASS | dense_thm2={max_err_thm2:.2e} | dense_thm5={max_err_thm5:.2e} | min_theta1_D5_100={float(min_analytic_exc):.6f}")
    for r in nstar_rows:
        print(f"  D={r['D']:2d}: N_*={r['N_star']} ({r['N_star_12']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
