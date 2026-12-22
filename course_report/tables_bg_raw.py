#!/usr/bin/env python3
"""LaTeX table body and macros for the course report's background-shift table, from bg_raw_units.json.

  python course_report/analysis_bg_raw.py      # writes results/bg_raw_units.json
  python course_report/tables_bg_raw.py        # writes tables/{tab_bg,tab_bg_head,macros_bg}.tex

The three files are \\input by the report's table environment; every number in that table comes from
here, so the report and this repository cannot drift apart.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TAB = HERE / "tables"
TAB.mkdir(exist_ok=True)
B = json.load(open(HERE / "results" / "bg_raw_units.json"))
T = ("alphagenome1_api", "alphagenome2_api", "borzoi", "cerberus")
HEAD = {"alphagenome1_api": "\\textcolor{ag}{\\textbf{AlphaGenome}}",
        "alphagenome2_api": "\\textcolor{agt}{\\textbf{AlphaGenome 2}}",
        "borzoi": "\\textcolor{bz}{\\textbf{Borzoi}}",
        "cerberus": "\\textcolor{cb}{\\textbf{Cerberus}}"}
SHORT = {"alphagenome1_api": "AG1", "alphagenome2_api": "AG2", "borzoi": "BZ", "cerberus": "CB"}


def p2(x):                      # fraction, leading zero dropped
    return f"{x:.2f}".replace("0.", ".")


def x2(x):                      # unit-free ratio
    return f"{x:.2f}"


def md(x):                      # median |change|, raw units x 1e-3
    return f"{1000 * x:.1f}"


NC = 1 + len(T)
ROWS = [
    ("head", "\\textbf{The floor} --- a biologically neutral, grid-aligned input shift"),
    ("r", "\\quad $+128$\\,bp window shift (Benchmark I)", lambda d: "\\textbf{" + md(d["floor_128bp"]) + "}"),
    ("head", "\\textbf{Negative controls} --- backgrounds that \\emph{cannot} interact: the change should be 0"),
    ("r", "\\quad benign SNV in the same codon, synonymous (1--2\\,bp)",
     lambda d: md(d["codon_cannot_interact"])),
    ("r", "\\quad one benign SNV near (3--245\\,bp)", lambda d: md(d["near"])),
    ("r", "\\quad one benign SNV far (${\\sim}135$\\,kb)", lambda d: md(d["far"])),
    ("r", "\\quad a real 1000 Genomes haplotype", lambda d: md(d["haplotype"])),
    ("r", "\\quad ten benign SNVs within 255\\,bp", lambda d: md(d["dose10"])),
    ("head", "\\textbf{Positive controls} --- backgrounds that \\emph{must} interact: the change must be non-zero"),
    ("r", "\\quad same codon, protein changed or stop lost (1--2\\,bp)", lambda d: md(d["codon_must_interact"])),
    ("r", "\\quad second stop in cis: near ($\\le36$\\,bp) / far ($\\ge256$\\,bp)",
     lambda d: f"{md(d['second_stop_near'])} / {md(d['second_stop_far'])}"),
    ("r", "\\quad stop removed / stop kept: the change reverses the sign of $D(0)$",
     lambda d: f"{p2(d['stop_lost_sign_reversed'])} / {p2(d['stop_kept_sign_reversed'])}"),
]

lines = []
for row in ROWS:
    if row[0] == "head":
        lines.append("\\multicolumn{" + str(NC) + "}{l}{" + row[1] + "}\\\\[1pt]")
    else:
        lines.append(row[1] + " & " + " & ".join(row[2](B[t]) for t in T) + " \\\\")
(TAB / "tab_bg.tex").write_text("\n".join(lines) + "\n")
(TAB / "tab_bg_head.tex").write_text("& " + " & ".join(HEAD[t] for t in T) + " \\\\\n")

M = {}
for t in T:
    d, k = B[t], SHORT[t]
    M[f"bgFloor{k}"] = md(d["floor_128bp"])
    M[f"bgCodon{k}"] = md(d["codon_cannot_interact"])
    M[f"bgCodonOverFloor{k}"] = x2(d["codon_cannot_interact_over_floor"])
    M[f"bgCodonPos{k}"] = md(d["codon_must_interact"])
    M[f"bgCodonPosOverFloor{k}"] = x2(d["codon_must_interact_over_floor"])
    M[f"bgNear{k}"] = md(d["near"])
    M[f"bgNearOverFloor{k}"] = x2(d["near_over_floor"])
    M[f"bgFar{k}"] = md(d["far"])
    M[f"bgFarOverFloor{k}"] = x2(d["far_over_floor"])
    M[f"bgHap{k}"] = md(d["haplotype"])
    M[f"bgDose{k}"] = md(d["dose10"])
    M[f"bgMaskNear{k}"] = md(d["second_stop_near"])
    M[f"bgMaskFar{k}"] = md(d["second_stop_far"])
    M[f"bgRevert{k}"] = p2(d["stop_lost_sign_reversed"])
    M[f"bgRevertCtl{k}"] = p2(d["stop_kept_sign_reversed"])
c = B["counts"]
M["bgNpairs"] = f"{c['n_pairs']:,}"
M["bgNfocal"] = f"{c['n_focal']:,}"
M["bgNpos"] = f"{c['n_positive_pairs']:,}"
num = {str(i): w for i, w in enumerate("zero one two three four five six seven eight nine".split())}
with open(TAB / "macros_bg.tex", "w") as fh:
    fh.write("\\newcommand{\\bgTabStart}{\\begin{tabular}{@{}l" + "c" * len(T) + "@{}}}\n")
    for key, v in M.items():
        fh.write("\\newcommand{\\" + "".join(num.get(ch, ch) for ch in key) + "}{" + v + "}\n")
print("wrote", TAB / "tab_bg.tex,", TAB / "tab_bg_head.tex,", TAB / "macros_bg.tex")
