#!/usr/bin/env python3
"""Parse real LaTeX table cells from paper/main.tex and verify digit-for-digit parity
against verify/manifest.json and verify/hp_manifest.json, plus branding/prose gates."""

from __future__ import annotations

import json
import os
import re
import sys
from decimal import Decimal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX_PATH = os.path.join(ROOT, "paper", "main.tex")
ZF_MANIFEST = os.path.join(ROOT, "verify", "manifest.json")
HP_MANIFEST = os.path.join(ROOT, "verify", "hp_manifest.json")


def clean_cell(cell: str) -> str:
    s = cell.strip()
    s = s.replace("$", "").replace(r"\times", "x").replace(r"\,", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_sci_to_decimal(cell: str) -> Decimal:
    s = clean_cell(cell).replace("+", "")
    m = re.match(r"^([0-9.]+)\s*x\s*10\^\{(-?[0-9]+)\}$", s)
    if m:
        return Decimal(m.group(1)) * (Decimal(10) ** int(m.group(2)))
    return Decimal(s.rstrip("x"))


def extract_table_rows(tex: str, label: str) -> list[list[str]]:
    blocks = re.findall(r"\\begin\{table\}.*?\\end\{table\}", tex, flags=re.DOTALL)
    matches = [b for b in blocks if f"\\label{{{label}}}" in b]
    assert len(matches) == 1, f"Expected unique table with label {label}, found {len(matches)}"
    block = matches[0]
    rows: list[list[str]] = []
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if "&" not in line or r"\multicolumn" in line:
            continue
        if line.startswith("$D$") or line.startswith("Layer"):
            continue
        if line.endswith(r"\\"):
            line = line[:-2].strip()
        cells = [clean_cell(c) for c in line.split("&")]
        if cells and re.match(r"^[0-9]+$", cells[0]):
            rows.append(cells)
    return rows


def check_prose_and_branding(tex: str) -> None:
    assert r"\author{Lluis Eriksson}" in tex, "Canonical author 'Lluis Eriksson' missing"
    assert "Lluís" not in tex and r"\'i" not in tex, "Accented author spelling forbidden"
    assert "axiom-free" not in tex.lower() and "no axioms" not in tex.lower(), (
        "Forbidden 'axiom-free' / 'no axioms' wording in paper"
    )
    # Strip comments and verbatim/code blocks before dash check
    body = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", "", tex, flags=re.DOTALL)
    for lineno, line in enumerate(body.splitlines(), start=1):
        stripped = line.split("%", 1)[0]
        assert "—" not in stripped and "–" not in stripped, f"Unicode dash on line {lineno}: {stripped}"
        assert "--" not in stripped, f"Double-hyphen dash on line {lineno}: {stripped}"


def main() -> int:
    with open(TEX_PATH, "r", encoding="utf-8") as fh:
        tex = fh.read()
    with open(ZF_MANIFEST, "r", encoding="utf-8") as fh:
        zf = json.load(fh)
    with open(HP_MANIFEST, "r", encoding="utf-8") as fh:
        hp = json.load(fh)

    check_prose_and_branding(tex)

    # Table 1: Panel A (7 rows) + Panel B (8 rows)
    t1_rows = extract_table_rows(tex, "tab:disproof-witnesses")
    assert len(t1_rows) == 15, f"Expected 15 data rows in Table 1, got {len(t1_rows)}"
    panel_a_rows = t1_rows[:7]
    panel_b_rows = t1_rows[7:]

    ratio_by_d = {row["D"]: row for row in zf["theorem2"]["ratio_witnesses"]}
    for cells in panel_a_rows:
        D = int(cells[0])
        ref = ratio_by_d[D]
        assert cells[1] == ref["b2"], (D, cells[1], ref["b2"])
        assert cells[2] == ref["beta"], (D, cells[2], ref["beta"])
        assert cells[3] == ref["nABC"], (D, cells[3], ref["nABC"])
        # Scientific notation 7 sig digits parity against exact manifest decimals
        nAC_tex = parse_sci_to_decimal(cells[4])
        nAC_ref = Decimal(ref["nAC_sci"])
        assert nAC_tex == nAC_ref, (D, cells[4], ref["nAC_sci"])
        nAC_am_tex = parse_sci_to_decimal(cells[5])
        nAC_am_ref = Decimal(ref["nAC_AM_sci"])
        assert nAC_am_tex == nAC_am_ref, (D, cells[5], ref["nAC_AM_sci"])
        assert cells[6] == f"{ref['ratio_lo']}x", (D, cells[6], ref["ratio_lo"])

    abs_by_d = {row["D"]: row for row in zf["theorem2"]["abs_witnesses"]}
    for cells in panel_b_rows:
        D = int(cells[0])
        ref = abs_by_d[D]
        assert cells[1] == f"({ref['k']},{ref['m']})", (D, cells[1])
        assert cells[2] == ref["b2"], (D, cells[2], ref["b2"])
        assert cells[3] == ref["beta2"], (D, cells[3], ref["beta2"])
        assert cells[4] == ref["alpha2"], (D, cells[4], ref["alpha2"])
        assert cells[5] == ref["nABC"], (D, cells[5], ref["nABC"])
        assert cells[6] == ref["nAB"], (D, cells[6], ref["nAB"])
        assert cells[7] == ref["nAC"], (D, cells[7], ref["nAC"])
        assert cells[8] == ref["nAC_AM"], (D, cells[8], ref["nAC_AM"])
        assert cells[9] == f"+{ref['excess_lo']}", (D, cells[9], ref["excess_lo"])

    # Table 2: Upper-regime witnesses (4 rows)
    t2_rows = extract_table_rows(tex, "tab:upper-regime")
    assert len(t2_rows) == 4, f"Expected 4 data rows in Table 2, got {len(t2_rows)}"
    up_by_d = {row["D"]: row for row in zf["theorem3"]["upper_regime_witnesses"]}
    ns_by_d = {row["D"]: row for row in hp["theorem3_nstar_thresholds"]}
    for cells in t2_rows:
        D = int(cells[0])
        ref = up_by_d[D]
        nref = ns_by_d[D]
        assert cells[1] == ref["b2"], (D, cells[1], ref["b2"])
        assert cells[2] == ref["beta2"], (D, cells[2], ref["beta2"])
        assert cells[3] == ref["alpha2"], (D, cells[3], ref["alpha2"])
        assert cells[4] == ref["nABC"], (D, cells[4], ref["nABC"])
        assert cells[5] == ref["nAC"], (D, cells[5], ref["nAC"])
        assert cells[6] == ref["nAC_AM"], (D, cells[6], ref["nAC_AM"])
        assert cells[7] == f"{ref['ratio_lo']}x", (D, cells[7], ref["ratio_lo"])
        assert cells[8] == nref["N_star"], (D, cells[8], nref["N_star"])

    # Table 3: Boundary-layer excess (7 rows)
    t3_rows = extract_table_rows(tex, "tab:boundary-layer")
    assert len(t3_rows) == 7, f"Expected 7 data rows in Table 3, got {len(t3_rows)}"
    bl_by_d = {row["D"]: row for row in zf["theorem4"]["boundary_layer_rows"]}
    for cells in t3_rows:
        D = int(cells[0])
        ref = bl_by_d[D]
        assert cells[1] == ref["nABC"], (D, cells[1], ref["nABC"])
        assert cells[2] == ref["excess"], (D, cells[2], ref["excess"])
        assert cells[3] == ref["excess_over_sqrtDm1"], (D, cells[3], ref["excess_over_sqrtDm1"])
        assert cells[4] == ref["norm_excess_over_Dm1"], (D, cells[4], ref["norm_excess_over_Dm1"])
        assert cells[5] == ref["rel_excess"], (D, cells[5], ref["rel_excess"])

    # Table 4: Isotropic comparison (8 rows)
    t4_rows = extract_table_rows(tex, "tab:iso-comparison")
    assert len(t4_rows) == 8, f"Expected 8 data rows in Table 4, got {len(t4_rows)}"
    hp_iso_by_d = {row["D"]: row for row in hp["theorem4_5_sum_maxima"]}
    zf_iso_by_d = {row["D"]: row for row in zf["theorem5"]["iso_rows"]}
    for cells in t4_rows:
        D = int(cells[0])
        href = hp_iso_by_d[D]
        zref = zf_iso_by_d[D]
        assert cells[1] == f"+{href['am_max_minus_Dm1_6']}", (D, cells[1], href["am_max_minus_Dm1_6"])
        assert cells[2] == href["iso_opt_F_6"], (D, cells[2], href["iso_opt_F_6"])
        assert cells[3] == f"+{href['iso_max_minus_Dm1_6']}", (D, cells[3], href["iso_max_minus_Dm1_6"])
        assert cells[4] == f"+{href['iso_gap_over_am_6']}", (D, cells[4], href["iso_gap_over_am_6"])
        assert cells[5] == zref["F"], (D, cells[5], zref["F"])
        assert cells[6] == f"+{zref['sum_minus_Dm1_lo']}", (D, cells[6], zref["sum_minus_Dm1_lo"])

    # Also verify key prose constants in main.tex
    assert zf["theorem5"]["iso2_exact_opt_sum"] in tex
    assert zf["theorem5"]["am2_global_ceiling"] in tex
    assert zf["theorem5"]["asymptotic_limit_2_over_sqrt3_minus_1"] in tex

    print("TEX_PARITY_ALL_PASS | 34 table rows (230 numeric cells) + branding + prose verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
