"""Comprehensive verification suite with AST (0,0,0) audit, dense partial-transpose
cross-checks, and adversarial negative controls."""

from __future__ import annotations

import ast
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZF_PATH = os.path.join(ROOT, "verify", "verify_zero_float.py")
HP_PATH = os.path.join(ROOT, "verify", "hp_check.py")
PARITY_PATH = os.path.join(ROOT, "verify", "check_tex_parity.py")


def partial_transpose_A(rho: np.ndarray, dA: int, dB: int) -> np.ndarray:
    t = rho.reshape(dA, dB, dA, dB)
    return np.transpose(t, (2, 1, 0, 3)).reshape(dA * dB, dA * dB)


def neg_from_rho(rho: np.ndarray, dA: int, dB: int) -> float:
    eigs = np.linalg.eigvalsh(partial_transpose_A(rho, dA, dB))
    return float(2.0 * np.sum(np.maximum(0.0, -eigs)))


def am_curve_d2(nAB: float, nABC: float) -> float:
    """Exact Allen-Meyer 2x2x2 outer boundary N_AC^AM(nAB; nABC) via c=0 upper branch."""
    if nABC <= 1e-15:
        return 0.0
    # s0 in [0, 1/2] solving 2*sqrt(s0*(1-s0)) = nABC => s0 = (1 - sqrt(1 - nABC^2))/2
    s0 = 0.5 * (1.0 - np.sqrt(max(0.0, 1.0 - nABC * nABC)))
    d02 = 1.0 - s0
    # nAB = sqrt((1-f)^2 s0^2 + 4 f s0 d0^2) - (1-f) s0; solve for f in [0, 1] via bisection
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = np.sqrt((1.0 - mid) ** 2 * s0 * s0 + 4.0 * mid * s0 * d02) - (1.0 - mid) * s0
        if val < nAB:
            lo = mid
        else:
            hi = mid
    f = 0.5 * (lo + hi)
    return float(np.sqrt(f * f * s0 * s0 + 4.0 * (1.0 - f) * s0 * d02) - f * s0)


def test_zero_float_ast_0_0_0() -> None:
    """Strict AST (0, 0, 0) audit: 0 float literals, 0 float/math-float calls, 0 forbidden imports."""
    with open(ZF_PATH, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=ZF_PATH)

    forbidden_imports = {"numpy", "scipy", "mpmath", "decimal", "cmath", "statistics"}
    forbidden_math_attrs = {"sqrt", "log", "exp", "sin", "cos", "tan", "pow", "fabs", "fsum"}
    float_literals = 0
    float_calls = 0
    bad_imports = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_literals += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_imports:
                    bad_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in forbidden_imports:
                bad_imports += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in {"float", "complex"}:
                float_calls += 1
            elif isinstance(node.func, ast.Attribute) and node.func.attr in forbidden_math_attrs:
                float_calls += 1

    assert (float_literals, float_calls, bad_imports) == (0, 0, 0)


def test_verification_scripts_pass() -> None:
    for script in (ZF_PATH, HP_PATH, PARITY_PATH):
        res = subprocess.run([sys.executable, script], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"{script} failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_negative_control_three_qubit_am_bound_never_violated() -> None:
    """Adversarial control: 150 Haar-random pure states in C^2 x C^2 x C^2 must satisfy
    Allen-Meyer's exact 2x2x2 bound (confirming violations are genuine D >= 3 / d_C > 2 phenomena)."""
    rng = np.random.default_rng(20261218)
    for _ in range(150):
        z = rng.normal(size=8) + 1j * rng.normal(size=8)
        psi = (z / np.linalg.norm(z)).reshape(2, 2, 2)
        rhoA = np.einsum("ijk,ljk->il", psi, psi.conj())
        svals = np.sqrt(np.maximum(0.0, np.linalg.eigvalsh(rhoA)))
        nABC = float(np.sum(svals) ** 2 - 1.0)
        rhoAB = np.einsum("ijk,mnk->ijmn", psi, psi.conj()).reshape(4, 4)
        rhoAC = np.einsum("ijk,ljn->ikln", psi, psi.conj()).reshape(4, 4)
        nAB = neg_from_rho(rhoAB, 2, 2)
        nAC = neg_from_rho(rhoAC, 2, 2)
        bound = am_curve_d2(nAB, nABC)
        assert nAC <= bound + 1e-10, f"Unexpected 3-qubit violation: {nAC} > {bound} (nAB={nAB}, nABC={nABC})"


def test_negative_control_am_c_positive_and_lower_branch() -> None:
    """Adversarial control for Theorem 1(a)-(b):
    - On upper branch (d^2 >= s), c > 0 strictly shrinks both N_AC and N_AB vs (a^2+c^2/2, b^2+c^2/2, 0).
    - On lower branch (d^2 <= s), N_AB + N_AC <= N_ABC always holds for all c >= 0."""
    def am_negs_dense(D: int, d: float, a: float, b: float, c: float) -> tuple[float, float, float]:
        psi = np.zeros((D, D, D), dtype=np.float64)
        psi[0, 0, 0] = d
        for j in range(1, D):
            psi[j, 0, j] = a
            psi[j, j, 0] = b
            psi[j, j, j] = c
        s = a * a + b * b + c * c
        nABC = (d + (D - 1) * np.sqrt(s)) ** 2 - 1.0
        rhoAB = np.einsum("ijk,mnk->ijmn", psi, psi).reshape(D * D, D * D)
        rhoAC = np.einsum("ijk,ljn->ikln", psi, psi).reshape(D * D, D * D)
        return nABC, neg_from_rho(rhoAB, D, D), neg_from_rho(rhoAC, D, D)

    # Upper branch D=3, 4: c > 0 strictly worse than shifted c=0
    for D in (3, 4):
        s = 0.7 / D
        d = np.sqrt(1.0 - (D - 1) * s)
        a2, b2, c2 = 0.25 * s, 0.45 * s, 0.30 * s
        nABC1, nAB1, nAC1 = am_negs_dense(D, d, np.sqrt(a2), np.sqrt(b2), np.sqrt(c2))
        nABC2, nAB2, nAC2 = am_negs_dense(D, d, np.sqrt(a2 + 0.5 * c2), np.sqrt(b2 + 0.5 * c2), 0.0)
        assert abs(nABC1 - nABC2) < 1e-14
        assert nAB2 > nAB1 + 1e-4 and nAC2 > nAC1 + 1e-4

    # Lower branch D=3, 4: N_AB + N_AC <= N_ABC always
    for D in (3, 4):
        for frac in (1.1, 1.25):
            s = min(frac / D, 0.95 / (D - 1))
            d = np.sqrt(1.0 - (D - 1) * s)
            for (wa, wb, wc) in [(0.5, 0.5, 0.0), (0.3, 0.4, 0.3), (0.1, 0.2, 0.7)]:
                nABC, nAB, nAC = am_negs_dense(D, d, np.sqrt(wa * s), np.sqrt(wb * s), np.sqrt(wc * s))
                assert nAB + nAC <= nABC + 1e-12


def test_negative_control_nonorthogonal_perturbation_breaks_block_formula() -> None:
    """Adversarial control for Theorem 2(a): adding a non-orthogonal |111> term to the
    two-block state must break the closed-form 2x2 formula (proving tests are sensitive)."""
    D, k, m = 3, 1, 1
    b, beta, alpha = 0.4, 0.2, 0.1
    d = np.sqrt(1.0 - b * b - beta * beta - alpha * alpha)
    psi = np.zeros((D, D, D), dtype=np.float64)
    psi[0, 0, 0] = d
    psi[1, 1, 0] = b
    psi[2, 2, 0] = beta
    psi[2, 0, 2] = alpha
    # Unperturbed matches closed form to 1e-15
    rhoAC = np.einsum("ijk,ljn->ikln", psi, psi).reshape(D * D, D * D)
    formula_nAC = np.sqrt(beta ** 4 + 4.0 * d * d * alpha * alpha) - beta * beta
    assert abs(neg_from_rho(rhoAC, D, D) - formula_nAC) < 1e-14
    # Perturb with non-orthogonal component |2,2,2> and renormalize
    psi[2, 2, 2] = 0.25
    psi /= np.linalg.norm(psi)
    rhoAC_pert = np.einsum("ijk,ljn->ikln", psi, psi).reshape(D * D, D * D)
    assert abs(neg_from_rho(rhoAC_pert, D, D) - formula_nAC) > 1e-3
