# Disproof of the Allen-Meyer Achievable-Negativity Conjecture in All Dimensions D >= 3 and Exact Asymptotics of Generalized-W Monogamy

Author: **Lluis Eriksson** (December 2026)

Companion verification and formalization repository for the paper resolving both higher-dimensional conjectures of G. W. Allen and D. A. Meyer, *"Polynomial Monogamy Relations for Entanglement Negativity"*, *Phys. Rev. Lett.* **118**, 080402 (2017) (`arXiv:1502.04807`).

## Summary of Main Results

1. **Theorem 1 (Exact Characterization of R_AM(D), All D >= 2):** Proves that the outer boundary of the four-parameter Allen-Meyer region is attained exclusively at `c = 0` on the upper branch `d >= 1/sqrt(D)`, with exact finite boundary slope `S_AM(D, N_0) = (D - 2 + 2 d_0^2/s_0)/(D - 1 + d_0/sqrt(s_0))`.
2. **Theorem 2 (All-D >= 3 Disproof of the Achievable-Set Conjecture):** Introduces an explicit two-block four-parameter pure state in `C^D x C^D x C^D` with exact `1x1` and `2x2` partial-transpose blocks. On every interior slice `N_0 in (0, D-2]` the boundary slope and violation ratio `N_{A|C}/N_{A|C}^{AM}` diverge to `+infty`, while balanced splits sustain a dimension-persistent `Theta(1)` absolute violation exceeding `0.0036` across `D in {3,4,5,6,10,20,50,100}`.
3. **Theorem 3 (Asymmetric Spectral Boundary-Slope Law):** Derives the exact rank-one-plus-diagonal spectral formula for the maximum boundary slope across the full `(2D-1)`-parameter generalized-W class and certifies strict symmetry-breaking violations in the upper regime `N_0 > D - 2` for `D in {3,4,5,10}`.
4. **Theorem 4 (Exact Theta(D^{-1/2}) Asymptotics and Sharp Generalized-W Ceilings):** Refutes the conjectured `O(1/D)` linear-monogamy error scaling via the `d = 1/sqrt(2)` boundary layer (`Excess = (sqrt(2)-1)*sqrt(D-1) - 1/2 + O(D^{-1/2})`), and proves the matching sharp upper bound `N_{A|B} + N_{A|C} <= N_{A|BC} + (sqrt(2)-1)*sqrt(D-1)` and the universal strict ceiling `N_{A|B} + N_{A|C} < D - 7/8` across the full `(2D-1)`-parameter generalized-W class for all `D >= 2`.
5. **Theorem 5 (Dimension-Dependence Dichotomy in C^D x C^D x C^{D^2}):** Derives the exact closed-form negativities of canonical purifications of `D x D` isotropic states, showing that their pairwise sum strictly beats the Allen-Meyer global maximum for every `D >= 2` (`(3*sqrt(3)-1)/4 > (8*sqrt(2)-4)/7` at `D = 2`) and strictly beats the universal generalized-W ceiling `D - 7/8` for all `D >= 11` at `F = 2/3`, approaching `(D - 1) + 2/sqrt(3) - 1`.

## Verification Layers & Reproduction

| Layer | Engine | Scope |
|---|---|---|
| `verify/verify_zero_float.py` | Pure `int`, `isqrt`, `Fraction` (AST `(0,0,0)`) | Exact rational identities, directed-rounding interval witnesses (Tables 1, 2, 3, 4), quadratic discriminants (`D in [2, 500]`), SOS identity, and `D in {2..10}` exact rational separations |
| `verify/hp_check.py` | 60-digit `mpmath` + dense `numpy.linalg.eigvalsh` | 60-digit recomputation, dense `D^2 x D^2` and `D^3 x D^3` partial-transpose cross-checks, numerical two-block thresholds `N_*(D)`, Table 4 exact maxima |
| `verify/check_tex_parity.py` | Automated LaTeX table parser | Digit-for-digit parity of all 34 table rows (206 numeric cells) in `paper/main.tex` against manifests |
| `tests/test_all.py` | `pytest -W error` | AST `(0,0,0)` audit, script suite, dense cross-checks, adversarial negative controls |
| `lean/AllenMeyerNegativity/Core.lean` | Lean 4.36.0 pure `Init`, `-DwarningAsError=true` | 17 machine-checked theorems over `Int` with zero `sorry`/`admit`/`native_decide` and standard axioms subset of `{propext, Quot.sound}` (`AuditAxioms.lean`) |

### Commands

```bash
python verify/verify_zero_float.py
python verify/hp_check.py
python verify/check_tex_parity.py
python figures/make_figures.py
pytest -W error tests/test_all.py
cd lean && lake build && lake env lean AuditAxioms.lean
```

## License

MIT License (see `LICENSE`).
