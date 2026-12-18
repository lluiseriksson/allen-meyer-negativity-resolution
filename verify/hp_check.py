#!/usr/bin/env python3
"""High-precision (60-digit mpmath) independent verifier and direct dense-matrix
eigendecomposition cross-checker for the Allen-Meyer negativity resolution.

Outputs verify/hp_manifest.json and prints HP_ALL_PASS.
"""

import json
import os
import sys
import mpmath as mp
import numpy as np

mp.mp.dps = 60


def hp_am_s0_d0(D: int, N0: mp.mpf):
    lo = mp.mpf(0)
    hi = mp.mpf(1) / D
    for _ in range(220):
        mid = (lo + hi) / 2
        val = (D - 1) * (D - 2) * mid + 2 * (D - 1) * mp.sqrt(mid * (1 - (D - 1) * mid))
        if val < N0:
            lo = mid
        else:
            hi = mid
    s0 = (lo + hi) / 2
    d0 = mp.sqrt(1 - (D - 1) * s0)
    return s0, d0


def hp_am_nAC(D: int, nAB: mp.mpf, nABC: mp.mpf) -> mp.mpf:
    s0, d0 = hp_am_s0_d0(D, nABC)
    d2 = d0 * d0
    lo, hi = mp.mpf(0), mp.mpf(1)
    for _ in range(220):
        f = (lo + hi) / 2
        a2, b2 = (1 - f) * s0, f * s0
        val = (D - 1) * (D - 2) * b2 + (D - 1) * (mp.sqrt(a2 * a2 + 4 * b2 * d2) - a2)
        if val < nAB:
            lo = f
        else:
            hi = f
    f = (lo + hi) / 2
    a2, b2 = (1 - f) * s0, f * s0
    return (D - 1) * (D - 2) * a2 + (D - 1) * (mp.sqrt(b2 * b2 + 4 * a2 * d2) - b2)


def hp_km_negs(D: int, k: int, m: int, b2: mp.mpf, beta2: mp.mpf, alpha2: mp.mpf):
    d2 = 1 - k * b2 - m * (beta2 + alpha2)
    d = mp.sqrt(d2)
    b = mp.sqrt(b2)
    beta = mp.sqrt(beta2)
    nABC = (d + k * b + m * mp.sqrt(beta2 + alpha2)) ** 2 - 1
    nAC = m * (m - 1) * alpha2 + m * (mp.sqrt(beta2 * beta2 + 4 * d2 * alpha2) - beta2)
    nAB = (k * b + m * beta) ** 2 - k * b2 - m * beta2 + 2 * k * d * b + m * (mp.sqrt(alpha2 * alpha2 + 4 * d2 * beta2) - alpha2)
    return nAC, nAB, nABC


def hp_S_AM(D: int, N0: mp.mpf) -> mp.mpf:
    s0, d0 = hp_am_s0_d0(D, N0)
    return (D - 2 + 2 * d0 * d0 / s0) / (D - 1 + d0 / mp.sqrt(s0))


def dense_triple_neg(T: np.ndarray, dA: int, dB: int, dC: int):
    T = T / np.linalg.norm(T)
    rhoA = np.einsum("ijk,ljk->il", T, T.conj())
    sv = np.sqrt(np.maximum(0.0, np.linalg.eigvalsh(rhoA)))
    nABC = float(np.sum(sv) ** 2 - 1.0)
    rhoAB = np.einsum("ijk,lmk->ijlm", T, T.conj()).reshape(dA * dB, dA * dB)
    R_AB = rhoAB.reshape(dA, dB, dA, dB).transpose(2, 1, 0, 3).reshape(dA * dB, dA * dB)
    nAB = float(np.sum(np.abs(np.linalg.eigvalsh(R_AB))) - 1.0)
    rhoAC = np.einsum("ijk,ljn->ikln", T, T.conj()).reshape(dA * dC, dA * dC)
    R_AC = rhoAC.reshape(dA, dC, dA, dC).transpose(2, 1, 0, 3).reshape(dA * dC, dA * dC)
    nAC = float(np.sum(np.abs(np.linalg.eigvalsh(R_AC))) - 1.0)
    return nAC, nAB, nABC


def check_dense_cross_checks() -> dict:
    # 1. Cross-check Theorem 2(a) closed-form block-diagonalization against full D^2 x D^2 eigvalsh for D=3,4,5,6
    max_err_thm2 = 0.0
    for D in [3, 4, 5, 6]:
        k = (D - 1) // 2 if D >= 5 else D - 2
        m = D - 1 - k
        b2 = 0.12
        beta2 = 0.015
        alpha2 = 0.0025
        d2 = 1.0 - k * b2 - m * (beta2 + alpha2)
        T = np.zeros((D, D, D))
        T[0, 0, 0] = np.sqrt(d2)
        for j in range(1, k + 1):
            T[j, j, 0] = np.sqrt(b2)
        for j in range(k + 1, D):
            T[j, j, 0] = np.sqrt(beta2)
            T[j, 0, j] = np.sqrt(alpha2)
        nAC_num, nAB_num, nABC_num = dense_triple_neg(T, D, D, D)
        nAC_hp, nAB_hp, nABC_hp = hp_km_negs(D, k, m, mp.mpf(b2), mp.mpf(beta2), mp.mpf(alpha2))
        err = max(abs(nAC_num - float(nAC_hp)), abs(nAB_num - float(nAB_hp)), abs(nABC_num - float(nABC_hp)))
        assert err < 1e-13, f"Dense cross-check Thm 2 failed at D={D}: err={err}"
        max_err_thm2 = max(max_err_thm2, err)

    # 2. Cross-check Theorem 5 exact 3-term operator identity & spectrum against full D^3 x D^3 eigvalsh for D=2,3,4
    max_err_thm5 = 0.0
    for D in [2, 3, 4]:
        for F in [0.6, 0.75, 0.84]:
            q = (1.0 - F) / (D * D - 1)
            a0 = np.sqrt(F) - np.sqrt(q)
            b0 = D * np.sqrt(q)
            T = np.zeros((D, D, D, D))
            for i in range(D):
                for j in range(D):
                    T[i, i, j, j] += a0 / D
                    T[i, j, i, j] += b0 / D
            nAC_num, nAB_num, nABC_num = dense_triple_neg(T.reshape(D, D, D * D), D, D, D * D)
            # Closed-form formula
            q_mp = (mp.mpf(1) - mp.mpf(F)) / (D * D - 1)
            nAB_th = D * mp.mpf(F) - 1
            nAC_th = D * (D - 2) * (D + 1) * q_mp + mp.sqrt(1 + 2 * D * D * q_mp - D * D * (3 * D * D - 4) * q_mp * q_mp) - (1 - D * D * q_mp)
            err = max(abs(nAB_num - float(nAB_th)), abs(nAC_num - float(nAC_th)), abs(nABC_num - (D - 1)))
            assert err < 1e-13, f"Dense cross-check Thm 5 failed at D={D}, F={F}: err={err}"
            max_err_thm5 = max(max_err_thm5, err)

    return {"max_err_thm2_dense": f"{max_err_thm2:.2e}", "max_err_thm5_dense": f"{max_err_thm5:.2e}"}


def compute_Nstar_thresholds() -> list:
    # Numerical 2-block symmetry-breaking threshold N_*(D) for Theorem 3 (Table 2)
    def max_slope_db(d, b):
        b = np.asarray(b, float)
        R = d + np.sum(b)
        c = 2 * d * d / (b * b) - 1.0
        w = R / b
        inv_sw = 1.0 / np.sqrt(w)
        M = np.outer(inv_sw, inv_sw) + np.diag(c / w)
        return float(np.max(np.linalg.eigvalsh(M)))

    rows = []
    for D in [3, 4, 5, 6, 10]:
        lo, hi = D - 2.0 + 1e-5, D - 1.0 - 1e-5
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            R = np.sqrt(mid + 1.0)
            sam = float(hp_S_AM(D, mp.mpf(mid)))
            beats = False
            for k in [1, D - 2]:
                m = D - 1 - k
                for b2 in np.linspace(1e-5, 1.0 / np.sqrt(m) - 1e-5, 400):
                    U = R - m * b2
                    V = 1.0 - m * b2 * b2
                    if U <= 0 or V <= 0:
                        continue
                    inner = k * ((k + 1) * V - U * U)
                    if inner < 0:
                        continue
                    d_try = (U + np.sqrt(inner)) / (k + 1)
                    b1 = (U - d_try) / k
                    if d_try > 1e-9 and b1 > 1e-9:
                        if max_slope_db(d_try, [b1] * k + [b2] * m) > sam + 1e-11:
                            beats = True
                            break
                if beats:
                    break
            if beats:
                lo = mid
            else:
                hi = mid
        nstar = 0.5 * (lo + hi)
        rows.append({
            "D": D,
            "N_star": f"{nstar:.6f}",
            "excess_above_Dm2": f"{nstar - (D - 2):.6f}",
            "S_AM_at_Dm2": f"{float(hp_S_AM(D, mp.mpf(D - 2))):.6f}",
        })
    return rows


def main() -> int:
    manifest_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as fh:
        zf = json.load(fh)

    # Cross-check ALL Theorem 2 ratio witnesses at 60-digit precision
    for row in zf["theorem2"]["ratio_witnesses"]:
        D, k, m = row["D"], row["k"], row["m"]
        p_b2, q_b2 = map(int, row["b2"].split("/"))
        p_be, q_be = map(int, row["beta"].split("/"))
        p_al, q_al = map(int, row["alpha"].split("/"))
        b2 = mp.mpf(p_b2) / q_b2
        beta = mp.mpf(p_be) / q_be
        alpha = mp.mpf(p_al) / q_al
        nAC, nAB, nABC = hp_km_negs(D, k, m, b2, beta * beta, alpha * alpha)
        am = hp_am_nAC(D, nAB, nABC)
        ratio = nAC / am
        assert mp.mpf(row["ratio_lo"]) <= ratio <= mp.mpf(row["ratio_hi"])
        assert abs(nABC - mp.mpf(row["nABC"])) < mp.mpf("1e-9")

    # Cross-check ALL Theorem 2 abs witnesses at 60-digit precision
    for row in zf["theorem2"]["abs_witnesses"]:
        D, k, m = row["D"], row["k"], row["m"]
        def parse_q(s):
            p, q = map(int, s.split("/"))
            return mp.mpf(p) / q
        nAC, nAB, nABC = hp_km_negs(D, k, m, parse_q(row["b2"]), parse_q(row["beta2"]), parse_q(row["alpha2"]))
        am = hp_am_nAC(D, nAB, nABC)
        exc = nAC - am
        assert abs(exc - mp.mpf(row["excess_lo"])) < mp.mpf("2e-6")

    # Cross-check Theorem 4(c) exact AM global sum maximum at 60-digit precision for Table 3
    am_sum_max_rows = []
    for D in [2, 3, 4, 5, 10, 50, 200, 1000]:
        # Exact stationary point of M(D, s) = (D-1)(D-2)s + (D-1)(sqrt(s^2 + 8s(1-(D-1)s)) - s)
        # Derivative in s = 0 <=> (D-3) + (1 + 4 - (8D-7)s?) Let's differentiate directly:
        # s^2 + 8s(1-(D-1)s) = 8s - (8D-9)s^2
        # d/ds [ (D-3)s + sqrt(8s - (8D-9)s^2) ] = 0
        # <=> (4 - (8D-9)s) / sqrt(8s - (8D-9)s^2) = -(D-3)
        # Square both sides!
        # (4 - (8D-9)s)^2 = (D-3)^2 * (8s - (8D-9)s^2)
        # Solve quadratic in s!
        A_q = (8 * D - 9) * ((8 * D - 9) + (D - 3) ** 2)
        B_q = -8 * ((8 * D - 9) + (D - 3) ** 2)
        C_q = 16
        # Wait: let's check sign of 4 - (8D-9)s: for D=2, -(D-3) = +1 > 0 so 4 - 7s > 0 => smaller root;
        # for D=3, 4 - 15s = 0 => s = 4/15!
        # for D>=4, -(D-3) < 0 so 4 - (8D-9)s < 0 => larger root!
        disc_q = mp.mpf(B_q) ** 2 - 4 * mp.mpf(A_q) * mp.mpf(C_q)
        r_small = (-B_q - mp.sqrt(disc_q)) / (2 * A_q)
        r_large = (-B_q + mp.sqrt(disc_q)) / (2 * A_q)
        s_opt = r_small if D == 2 else (mp.mpf(4) / 15 if D == 3 else r_large)
        M_opt = (D - 1) * (D - 3) * s_opt + (D - 1) * mp.sqrt(8 * s_opt - (8 * D - 9) * s_opt * s_opt)
        assert M_opt < D - mp.mpf(7) / 8
        # Also exact isotropic purification maximum over F in [1/D, 1] via golden-section in mpmath!
        def iso_tot(F_val):
            q = (1 - F_val) / (D * D - 1)
            disc = 1 + 2 * D * D * q - D * D * (3 * D * D - 4) * q * q
            return (D * F_val - 1) + D * (D - 2) * (D + 1) * q + mp.sqrt(disc) - (1 - D * D * q)
        a_g, b_g = mp.mpf(1) / D, mp.mpf(1)
        phi_g = (mp.sqrt(5) - 1) / 2
        for _ in range(180):
            c_g = b_g - phi_g * (b_g - a_g)
            d_g = a_g + phi_g * (b_g - a_g)
            if iso_tot(c_g) < iso_tot(d_g):
                a_g = c_g
            else:
                b_g = d_g
        F_opt = (a_g + b_g) / 2
        iso_opt = iso_tot(F_opt)
        assert iso_opt > M_opt, f"Expected isotropic max > AM max at D={D}"
        am_sum_max_rows.append({
            "D": D,
            "am_max_minus_Dm1": mp.nstr(M_opt - (D - 1), 10),
            "am_max_minus_Dm1_6": f"{float(M_opt - (D - 1)):.6f}",
            "iso_opt_F_6": f"{float(F_opt):.6f}",
            "iso_max_minus_Dm1": mp.nstr(iso_opt - (D - 1), 10),
            "iso_max_minus_Dm1_6": f"{float(iso_opt - (D - 1)):.6f}",
            "iso_gap_over_am_6": f"{float(iso_opt - M_opt):.6f}",
        })

    dense = check_dense_cross_checks()
    nstar_rows = compute_Nstar_thresholds()

    hp_out = {
        "status": "HP_ALL_PASS",
        "dps": 60,
        "dense_cross_checks": dense,
        "theorem3_nstar_thresholds": nstar_rows,
        "theorem4_5_sum_maxima": am_sum_max_rows,
        "constants": {
            "sqrt2_minus_1": mp.nstr(mp.sqrt(2) - 1, 15),
            "two_over_sqrt3_minus_1": mp.nstr(2 / mp.sqrt(3) - 1, 15),
            "am2_max_sum": mp.nstr((8 * mp.sqrt(2) - 4) / 7, 15),
            "iso2_max_sum": mp.nstr((3 * mp.sqrt(3) - 1) / 4, 15),
            "iso2_opt_F": mp.nstr((5 + mp.sqrt(3)) / 8, 15),
        },
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hp_manifest.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(hp_out, fh, indent=2)
    print(f"HP_ALL_PASS | dense_thm2={dense['max_err_thm2_dense']} | dense_thm5={dense['max_err_thm5_dense']}")
    for r in am_sum_max_rows:
        print(f"  D={r['D']:4d}: AM-(D-1)=+{r['am_max_minus_Dm1_6']} | ISO-(D-1)=+{r['iso_max_minus_Dm1_6']} (F*={r['iso_opt_F_6']}, gap=+{r['iso_gap_over_am_6']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
