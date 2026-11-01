"""Step 5: Figure 1 (Experiment 1) and Figure 2 (Experiment 2).

Corner annotations are read from results/stats.csv so the figures and the table
agree. Panel A plots ag_rank rather than splice_max_q: the plan licenses this
"if several pathogenic variants hit the quantile ceiling", and in this run every
variant sits above 0.98 on the quantile scale.
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.transforms import Bbox

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import CODE, LABEL, RESULTS

MODS = ["SPLICE_SITES", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS", "RNA_SEQ"]
MOD_LABELS = ["Sites", "Usage", "Junctions", "RNA-seq"]


def place_labels(ax, points, fontsize=7):
    """Annotate (x, y, text) points, picking the first offset that does not
    collide with an already-placed label or with any marker."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    offsets = [(6, 3), (6, -10), (-6, 3), (-6, -10), (6, 10), (-6, 10),
               (0, 12), (0, -14)]
    placed = []
    # keep labels clear of the markers themselves
    for px, py, _ in points:
        dx, dy = ax.transData.transform((px, py))
        placed.append(Bbox.from_bounds(dx - 6, dy - 6, 12, 12))
    for px, py, text in points:
        best = None
        for ox, oy in offsets:
            ha = "left" if ox >= 0 else "right"
            va = "bottom" if oy >= 0 else "top"
            ann = ax.annotate(text, (px, py), xytext=(ox, oy),
                              textcoords="offset points", fontsize=fontsize,
                              ha=ha, va=va)
            bb = ann.get_window_extent(renderer=renderer)
            if not any(bb.overlaps(q) for q in placed):
                placed.append(bb)
                best = ann
                break
            ann.remove()
        if best is None:  # every candidate collided; fall back to up-right
            ann = ax.annotate(text, (px, py), xytext=(6, 3),
                              textcoords="offset points", fontsize=fontsize)
            placed.append(ann.get_window_extent(renderer=renderer))


def marker_for(consequence):
    c = consequence.lower()
    if "frameshift" in c:
        return "^", False
    if "splice" in c:
        return "o", True
    return "s", False


def stat_row(stats_df, experiment, score, set_name):
    m = stats_df[(stats_df.experiment == experiment) & (stats_df.score == score)
                 & (stats_df["set"] == set_name)]
    if m.empty:
        raise SystemExit(f"stats.csv has no row for {experiment}/{score}/{set_name}")
    return m.iloc[0]


def load():
    ag = pd.read_csv(os.path.join(RESULTS, "variant_scores.csv"))
    ag["x"] = ag.clinvar_class.map(CODE)
    st = pd.read_csv(os.path.join(RESULTS, "stats.csv"))
    return ag, st


def figure1(ag, st):
    scored = ag.dropna(subset=["x"])
    vus = ag[ag.x.isna()]
    s = stat_row(st, "1_alphagenome", "splice_max_q", "primary")

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.5, 5.2),
                                   gridspec_kw={"width_ratios": [1.4, 1]})
    rng = np.random.default_rng(0)
    labels = []
    for _, r in scored.iterrows():
        xj = r.x + rng.uniform(-0.12, 0.12)
        mk, filled = marker_for(r.consequence)
        axA.scatter(xj, r.ag_rank, s=60, marker=mk, zorder=3,
                    facecolors="C0" if filled else "none", edgecolors="C0")
        labels.append((xj, r.ag_rank, r.hgvs_c))
    for c, g in scored.groupby("x"):
        axA.hlines(g.ag_rank.median(), c - 0.25, c + 0.25, color="0.3", zorder=2)
    if len(vus):
        axA.scatter(np.full(len(vus), 4.6), vus.ag_rank, c="0.6", s=60, zorder=3)
        for _, r in vus.iterrows():
            labels.append((4.6, r.ag_rank, r.hgvs_c))
    ticks = [0, 1, 2, 3] + ([4.6] if len(vus) else [])
    axA.set_xticks(ticks, LABEL + (["VUS"] if len(vus) else []))
    axA.set_xlim(-0.5, 6.4)
    axA.set_ylim(0, len(ag) + 1.4)
    axA.set_xlabel("ClinVar germline classification")
    axA.set_ylabel("AlphaGenome splicing rank\n(1 = weakest, N = most damaging)")
    axA.set_title("A. AlphaGenome splicing score by ClinVar class", fontsize=10, loc="left")
    axA.text(0.02, 0.97,
             f"Spearman ρ = {s.rho:.2f}\npermutation p = {s.p_rho:.4f}\n"
             f"AUROC = {s.auroc:.2f}\nn = {int(s.n)}",
             transform=axA.transAxes, va="top", fontsize=9,
             bbox=dict(fc="white", ec="0.8", alpha=0.9))
    handles = [
        plt.Line2D([], [], marker="o", ls="", mfc="C0", mec="C0", label="splice region"),
        plt.Line2D([], [], marker="s", ls="", mfc="none", mec="C0", label="other consequence"),
        plt.Line2D([], [], marker="^", ls="", mfc="none", mec="C0", label="frameshift (blind spot)"),
    ]
    axA.legend(handles=handles, fontsize=7, loc="lower right", framealpha=0.9)
    place_labels(axA, labels)

    # Panel B: per-output heatmap from the long table
    long = pd.read_parquet(os.path.join(RESULTS, "alphagenome_scores_long.parquet"))
    long = long[long.gene_name == "BRCA1"]
    long = long.assign(otype=long.output_type.astype(str),
                       abs_q=long.quantile_score.abs())
    heat = (long[long.otype.isin(MODS)]
            .pivot_table(index="variant_id", columns="otype", values="abs_q",
                         aggfunc="max")
            .reindex(columns=MODS))
    order = ag.sort_values(["x", "splice_max_q"]).variant_id
    heat = heat.reindex(order)
    # Every cell sits between ~0.93 and 1.0, so a 0-1 scale would be flat.
    vmin = float(np.nanmin(heat.values))
    im = axB.imshow(heat.values, vmin=vmin, vmax=1.0, cmap="Blues", aspect="auto")
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            val = heat.values[i, j]
            if np.isfinite(val):
                axB.text(j, i, f"{val:.4f}", ha="center", va="center", fontsize=6,
                         color="white" if val > vmin + 0.6 * (1 - vmin) else "0.2")
    axB.set_yticks(range(len(heat)),
                   ag.set_index("variant_id").loc[order, "hgvs_c"], fontsize=7)
    axB.set_xticks(range(len(MODS)), MOD_LABELS, fontsize=8)
    axB.set_title("B. Which output drove the score\n(max |quantile score|, BRCA1)",
                  fontsize=10, loc="left")
    fig.colorbar(im, ax=axB, label=f"max |quantile score| ({vmin:.2f}–1.00)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(RESULTS, f"fig1_alphagenome_vs_clinvar.{ext}"), dpi=200)
    plt.close(fig)
    print("wrote results/fig1_alphagenome_vs_clinvar.{pdf,png}")


def figure2(ag, st):
    avi = pd.read_csv(os.path.join(RESULTS, "avi_scores.csv"))
    avi["x"] = avi.clinvar_class.map(CODE)
    avi = avi.merge(ag[["variant_id", "splice_max_q", "ag_rank"]], on="variant_id")
    s = stat_row(st, "2_avi", "avi_phred", "primary")

    sc = avi.dropna(subset=["x", "avi_phred"])
    fig, (axC, axD) = plt.subplots(1, 2, figsize=(12.5, 5.2))

    mods = sorted(sc.top_modality.dropna().unique())
    col = {m: f"C{i}" for i, m in enumerate(mods)}
    rng = np.random.default_rng(0)
    labels_c = []
    for _, r in sc.iterrows():
        xj = r.x + rng.uniform(-0.12, 0.12)
        mk, filled = marker_for(r.consequence)
        axC.scatter(xj, r.avi_phred, s=60, marker=mk, zorder=3,
                    facecolors=col[r.top_modality] if filled else "none",
                    edgecolors=col[r.top_modality])
        labels_c.append((xj, r.avi_phred, r.hgvs_c))
    for y0, lab in [(10, "top 10%"), (20, "top 1%")]:
        axC.axhline(y0, ls="--", lw=0.8, color="0.6", zorder=1)
        axC.text(3.5, y0, lab, fontsize=7, va="bottom", color="0.4")
    vus = avi[avi.x.isna() & avi.avi_phred.notna()]
    if len(vus):
        axC.scatter(np.full(len(vus), 4.6), vus.avi_phred, c="0.6", s=60, zorder=3)
        for _, r in vus.iterrows():
            labels_c.append((4.6, r.avi_phred, r.hgvs_c))
    ticks = [0, 1, 2, 3] + ([4.6] if len(vus) else [])
    axC.set_xticks(ticks, LABEL + (["VUS"] if len(vus) else []))
    axC.set_xlim(-0.5, 6.4)
    axC.set_ylim(0, max(40, sc.avi_phred.max() * 1.25))
    axC.set_xlabel("ClinVar germline classification")
    axC.set_ylabel("AVI (PHRED-scaled rank)")
    axC.set_title("C. AVI score by ClinVar class", fontsize=10, loc="left")
    axC.text(0.02, 0.97,
             f"Spearman ρ = {s.rho:.2f}\npermutation p = {s.p_rho:.4f}\n"
             f"AUROC = {s.auroc:.2f}\nn = {int(s.n)}",
             transform=axC.transAxes, va="top", fontsize=9,
             bbox=dict(fc="white", ec="0.8", alpha=0.9))
    for m, c in col.items():
        axC.scatter([], [], color=c, label=m)
    axC.legend(title="Top contributor", fontsize=6.5, title_fontsize=7,
               loc="lower right", framealpha=0.9)
    place_labels(axC, labels_c)

    # Panel D: the two scores against each other
    for cls, g in avi.dropna(subset=["x", "avi_phred"]).groupby("x"):
        axD.scatter(g.ag_rank, g.avi_phred, s=60,
                    label=LABEL[int(cls)].replace("\n", " "), zorder=3)
    nolab = avi[avi.x.isna() & avi.avi_phred.notna()]
    if len(nolab):
        axD.scatter(nolab.ag_rank, nolab.avi_phred, s=60, c="0.6",
                    label="VUS", zorder=3)
    labels_d = [(r.ag_rank, r.avi_phred, r.hgvs_c)
                for _, r in avi.dropna(subset=["avi_phred"]).iterrows()]
    axD.set_xlim(0, len(avi) + 3.2)
    axD.set_ylim(0, avi.avi_phred.max() * 1.18)
    comp = pd.read_csv(os.path.join(RESULTS, "comparison.csv"))
    agree = comp[comp.metric == "spearman_splice_vs_avi"]
    if not agree.empty:
        axD.text(0.98, 0.04,
                 f"agreement: Spearman ρ = {agree.value.iloc[0]:.2f}",
                 transform=axD.transAxes, ha="right", va="bottom", fontsize=8,
                 bbox=dict(fc="white", ec="0.8", alpha=0.9))
    axD.set_xlabel("Experiment 1: AlphaGenome splicing rank\n"
                   "(rank form of splice_max_q, which saturates near 1)")
    axD.set_ylabel("Experiment 2: AVI PHRED")
    axD.set_title("D. The two scores against each other", fontsize=10, loc="left")
    axD.legend(fontsize=7, loc="upper left", framealpha=0.9)
    place_labels(axD, labels_d, fontsize=6.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(RESULTS, f"fig2_avi_vs_clinvar.{ext}"), dpi=200)
    plt.close(fig)
    print("wrote results/fig2_avi_vs_clinvar.{pdf,png}")


def figure3(ag):
    """Supplementary: the same Panel B on the raw scale, where separation lives."""
    long = pd.read_parquet(os.path.join(RESULTS, "alphagenome_scores_long.parquet"))
    long = long[long.gene_name == "BRCA1"]
    long = long.assign(otype=long.output_type.astype(str),
                       abs_raw=long.raw_score.abs())
    heat = (long[long.otype.isin(MODS)]
            .pivot_table(index="variant_id", columns="otype", values="abs_raw",
                         aggfunc="max")
            .reindex(columns=MODS))
    order = ag.sort_values(["x", "splice_max_q"]).variant_id
    heat = heat.reindex(order)
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(heat.values, cmap="Blues", aspect="auto",
                   vmin=0, vmax=float(np.nanmax(heat.values)))
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            val = heat.values[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if val > 0.6 * np.nanmax(heat.values) else "0.2")
    ax.set_yticks(range(len(heat)),
                  ag.set_index("variant_id").loc[order, "hgvs_c"], fontsize=7)
    ax.set_xticks(range(len(MODS)), MOD_LABELS, fontsize=8)
    ax.set_title("Supplementary: max |raw score| per output (BRCA1)",
                 fontsize=10, loc="left")
    fig.colorbar(im, ax=ax, label="max |raw score|")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(RESULTS, f"fig3_raw_scale_heatmap.{ext}"), dpi=200)
    plt.close(fig)
    print("wrote results/fig3_raw_scale_heatmap.{pdf,png}")


def main():
    ag, st = load()
    figure1(ag, st)
    figure2(ag, st)
    figure3(ag)


if __name__ == "__main__":
    main()
