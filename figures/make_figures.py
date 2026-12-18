#!/usr/bin/env python3
"""Generate publication-grade figures using 50-digit mpmath (no float64 underflow)."""

import json
import os
import mpmath as mp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

mp.mp.dps = 50

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.6,
})


def hp_am_s0_d0(D: int, N0: mp.mpf):
    lo, hi = mp.mpf(0), mp.mpf(1) / D
    for _ in range(170):
        mid = (lo + hi) / 2
        val = (D - 1) * (D - 2) * mid + 2 * (D - 1) * mp.sqrt(mid * (1 - (D - 1) * mid))
        if val < N0:
            lo = mid
        else:
            hi = mid
    s0 = (lo + hi) / 2
    return s0, mp.sqrt(1 - (D - 1) * s0)


def hp_am_nAC(D: int, nAB: mp.mpf, nABC: mp.mpf) -> mp.mpf:
    s0, d0 = hp_am_s0_d0(D, nABC)
    d2 = d0 * d0
    lo, hi = mp.mpf(0), mp.mpf(1)
    for _ in range(170):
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


def make_fig1(out_dir: str, zf: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # Panel A: D=3 violation ratio N_{A|C} / N_{A|C}^{AM} vs beta on slice N0 = 1 (b=1/2, alpha = beta^2 / 5)
    betas_exp = np.linspace(-3.0, -0.7, 36)
    betas = [mp.power(10, e) for e in betas_exp]
    ratios = []
    slopes = []
    for beta in betas:
        alpha = beta * beta / 5
        b2 = mp.mpf(1) / 4
        d2 = 1 - b2 - beta * beta - alpha * alpha
        d = mp.sqrt(d2)
        b = mp.sqrt(b2)
        nABC = (d + b + mp.sqrt(beta * beta + alpha * alpha)) ** 2 - 1
        nAC = mp.sqrt(beta ** 4 + 4 * d2 * alpha * alpha) - beta * beta
        nAB = 2 * b * (d + beta) + mp.sqrt(alpha ** 4 + 4 * d2 * beta * beta) - alpha * alpha
        am = hp_am_nAC(3, nAB, nABC)
        ratios.append(float(nAC / am))
        slopes.append(float(nAC / (nABC - nAB)))

    xs = [float(b) for b in betas]
    ax1.loglog(xs, ratios, color="#1f4e79", label=r"$\mathcal{N}_{A|C} / \mathcal{N}_{A|C}^{\mathrm{AM}}$ ($D=3$)")
    ax1.axhline(1.0, color="#666666", linestyle="--", linewidth=1.0, label=r"Allen-Meyer boundary ($=1$)")
    # Mark exact zero-float D=3 witness at beta = 1/150
    w3 = zf["theorem2"]["ratio_witnesses"][0]
    ax1.scatter([1.0 / 150.0], [float(w3["ratio_lo"])], color="#c0392b", zorder=5, s=36,
                label=rf"Certified $D=3$ witness (${float(w3['ratio_lo']):.2f}\times$)")
    ax1.invert_xaxis()
    ax1.set_xlabel(r"Minor-mode amplitude $\beta$ (decreasing $\to 0^+$)")
    ax1.set_ylabel(r"Multiplicative violation ratio $\mathcal{N}_{A|C} / \mathcal{N}_{A|C}^{\mathrm{AM}}$")
    ax1.set_title(r"(a) Unbounded slope blowup at $D=3$ ($\alpha = \beta^2/5$)")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel B: Certified witnesses + analytic all-D balanced-split sequence (D=5..100) + exact asymptote
    Ds = [r["D"] for r in zf["theorem2"]["abs_witnesses"]]
    excs = [float(r["excess_lo"]) for r in zf["theorem2"]["abs_witnesses"]]
    Ds_an = [5, 6, 8, 10, 14, 20, 30, 50, 75, 100]
    excs_an = []
    for D in Ds_an:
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
        excs_an.append(float(nAC - hp_am_nAC(D, nAB, nABC)))
    ax2.semilogx(Ds, excs, "o", color="#1b7837", markersize=5.8, zorder=4, label=r"Certified rational witnesses (Table 1B)")
    ax2.semilogx(Ds_an, excs_an, "--", color="#1f4e79", linewidth=1.4, label=r"Analytic balanced sequence ($D \geq 5$)")
    ax2.axhline(float((845 + 30 * mp.sqrt(13) - 540 * mp.sqrt(3)) / 3600), color="#c0392b", linestyle=":", linewidth=1.3,
                label=r"Exact limit $\approx 0.004961$")
    ax2.axhline(0.0, color="#666666", linestyle="--", linewidth=0.9)
    ax2.set_xlabel(r"Local Hilbert-space dimension $D$")
    ax2.set_ylabel(r"Absolute boundary violation $\mathcal{N}_{A|C} - \mathcal{N}_{A|C}^{\mathrm{AM}}$")
    ax2.set_title(r"(b) Dimension-persistent $\Theta(1)$ violation (balanced split)")
    ax2.set_ylim(-0.0003, 0.0056)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_violation_and_scaling.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig1_violation_and_scaling.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig2(out_dir: str, hp: dict):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))

    def S_AM(D, N0):
        s0, d0 = hp_am_s0_d0(D, mp.mpf(N0))
        return float((D - 2 + 2 * d0 * d0 / s0) / (D - 1 + d0 / mp.sqrt(s0)))

    def max_slope_db(d, b):
        b = np.asarray(b, float)
        R = d + np.sum(b)
        c = 2 * d * d / (b * b) - 1.0
        w = R / b
        inv_sw = 1.0 / np.sqrt(w)
        M = np.outer(inv_sw, inv_sw) + np.diag(c / w)
        return float(np.max(np.linalg.eigvalsh(M)))

    colors = {3: "#1f4e79", 4: "#c0392b", 5: "#1b7837", 10: "#7b3294"}
    deltas = np.concatenate([np.linspace(0.02, 0.15, 16), np.linspace(0.18, 0.85, 22)])
    for D in [3, 4, 5, 10]:
        ratios = []
        for delta in deltas:
            N0 = (D - 2) + delta
            R = np.sqrt(N0 + 1.0)
            sam = S_AM(D, N0)
            best = sam
            for k in [1, D - 2]:
                m = D - 1 - k
                for b2 in np.linspace(1e-4, 1.0 / np.sqrt(m) - 1e-4, 240):
                    U = R - m * b2
                    V = 1.0 - m * b2 * b2
                    if U <= 0 or V <= 0:
                        continue
                    inner = k * ((k + 1) * V - U * U)
                    if inner < 0:
                        continue
                    d_try = (U + np.sqrt(inner)) / (k + 1)
                    b1 = (U - d_try) / k
                    if d_try > 1e-8 and b1 > 1e-8:
                        val = max_slope_db(d_try, [b1] * k + [b2] * m)
                        if val > best:
                            best = val
            ratios.append(best / sam)
        ax.semilogy(deltas, ratios, color=colors[D], label=rf"$D={D}$")

    ax.axhline(1.0, color="#555555", linestyle="--", linewidth=1.0, label=r"Symmetric Allen-Meyer slope ($=1$)")
    ax.axvline(0.0, color="#222222", linestyle=":", linewidth=1.0)
    ax.set_xlabel(r"Slice offset $N_0 - (D - 2)$ in upper regime $(D-2, D-1)$")
    ax.set_ylabel(r"Two-block slope ratio $S_{\max}^{(2)}(D, N_0) / S_{\mathrm{AM}}(D, N_0)$")
    ax.set_title(r"Two-block boundary-slope advantage beyond $N_0 = D - 2$")
    ax.set_xlim(0.0, 0.85)
    ax.set_ylim(0.92, 40.0)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_slope_phase_transition.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig2_slope_phase_transition.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig3(out_dir: str, zf: dict, hp: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # Panel A: Boundary-layer excess / sqrt(D-1) approaching sqrt(2)-1 vs O(1/sqrt(D)) bulk decay
    Ds = [2, 3, 4, 5, 8, 12, 20, 40, 80, 150, 300, 600, 1000]
    bl_vals = [float((mp.sqrt(8 * D - 7) - 2 * mp.sqrt(D - 1) - 1) / (2 * mp.sqrt(D - 1))) for D in Ds]
    # Bulk scaling at d = 2/sqrt(D): (sqrt(1 + 32) - 1 - 4) / (4 + D-1) * (D-1) / sqrt(D-1) -> O(1/sqrt(D))
    bulk_vals = []
    for D in Ds:
        if D < 5:
            bulk_vals.append(np.nan)
        else:
            d2 = mp.mpf(4) / D
            s = (1 - d2) / (D - 1)
            nABC = (D - 1) * (D - 2) * s + 2 * (D - 1) * mp.sqrt(s * d2)
            nSum = (D - 1) * (D - 2) * s + (D - 1) * (mp.sqrt(s * s + 8 * s * d2) - s)
            bulk_vals.append(float((nSum - nABC) / mp.sqrt(D - 1)))

    ax1.semilogx(Ds, bl_vals, "o-", color="#1f4e79", markersize=4.5, label=r"Boundary layer ($d=1/\sqrt{2}$)")
    ax1.semilogx(Ds, bulk_vals, "s--", color="#d95f02", markersize=4.2, label=r"Fixed-bulk scaling ($d=2/\sqrt{D},\, D \geq 5$)")
    ax1.axhline(float(mp.sqrt(2) - 1), color="#1b7837", linestyle=":", linewidth=1.4,
                label=r"Sharp universal ceiling $\sqrt{2}-1$")
    ax1.set_xlabel(r"Local Hilbert-space dimension $D$")
    ax1.set_ylabel(r"$(\mathcal{N}_{A|B} + \mathcal{N}_{A|C} - \mathcal{N}_{A|BC}) / \sqrt{D - 1}$")
    ax1.set_title(r"(a) Exact $\Theta(\sqrt{D})$ excess refuting $O(1/D)$ rate")
    ax1.set_ylim(0.0, 0.46)
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="center right", frameon=True, framealpha=0.92)

    # Panel B: Sum ceiling excess max(N_AB + N_AC) - (D-1): AM / Gen-W (<= 1/8) vs Isotropic D x D x D^2 (<= 2/sqrt(3)-1)
    Ds2 = [r["D"] for r in hp["theorem4_5_sum_maxima"]]
    am_m = [float(r["am_max_minus_Dm1"]) for r in hp["theorem4_5_sum_maxima"]]
    iso_m = [float(r["iso_max_minus_Dm1"]) for r in hp["theorem4_5_sum_maxima"]]

    ax2.semilogx(Ds2, iso_m, "o-", color="#c0392b", markersize=5.0,
                 label=r"Isotropic purification ($D \times D \times D^2$)")
    ax2.semilogx(Ds2, am_m, "s-", color="#1f4e79", markersize=4.8,
                 label=r"Allen-Meyer / generalized-$W$ ($D \times D \times D$)")
    ax2.axhline(float(2 / mp.sqrt(3) - 1), color="#c0392b", linestyle=":", linewidth=1.2,
                label=r"$2/\sqrt{3} - 1 \approx 0.154701$")
    ax2.axhline(0.125, color="#1f4e79", linestyle="--", linewidth=1.2,
                label=r"Generalized-$W$ ceiling $1/8 = 0.125$")
    ax2.set_xlabel(r"Local Hilbert-space dimension $D$")
    ax2.set_ylabel(r"$\max(\mathcal{N}_{A|B} + \mathcal{N}_{A|C}) - (D - 1)$")
    ax2.set_title(r"(b) Isotropic ($D \times D \times D^2$) vs generalized-$W$ ($D \times D \times D$)")
    ax2.set_ylim(0.03, 0.175)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_asymptotics_and_isotropic.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, "fig3_asymptotics_and_isotropic.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "verify", "manifest.json"), "r", encoding="utf-8") as fh:
        zf = json.load(fh)
    with open(os.path.join(root, "verify", "hp_manifest.json"), "r", encoding="utf-8") as fh:
        hp = json.load(fh)
    out_dir = os.path.join(root, "figures")
    make_fig1(out_dir, zf)
    make_fig2(out_dir, hp)
    make_fig3(out_dir, zf, hp)
    print("FIGURES_ALL_GENERATED")


if __name__ == "__main__":
    main()
