#!/usr/bin/env python3
"""Redraw the benchmark's three figures from any predictions file.

The shipped PNGs in ../figures/ have no generator in the repo, so this script reconstructs
them. Figures 1 and 2 are read straight out of the quantities `evaluate.py` already computes,
so running this on ../alphagenome/predictions_rna.tsv must reproduce the published panels --
that is the fidelity check, and `--check` prints it.

  python make_figures.py --arm local     # -> figures/*_local.png, must match ../figures/*.png
  python make_figures.py --arm api       # -> figures/*_api.png
  python make_figures.py --check         # print figure values next to the published ones

Figure 3 is different. Its bars are the benchmark's own
`change(Ra, Rb) = median over tracks of |Rb - Ra| / MAD` (scripts/run/ag_data.py:144), a
pairwise distance between two calls' 371-track vectors. The shipped export keeps only each
call's change against its own baseline, and the per-track matrix behind it is the ~530 MB
array that is not in git -- so figure 3 cannot be recomputed for the local arm from anything
in this repo. For the API arm it can: run `run_tracks.py` first. With `--arm local` the script
therefore draws figure 3 from the published bar heights, flagged as such.
"""
import argparse, json, os, subprocess, sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
FIGS = f"{HERE}/figures"

# sampled from the published PNGs so the redraw is visually interchangeable with them
ORANGE, GREEN, BLUE, INK = "#eb6834", "#0e7a55", "#2a78d6", "#0b0b0b"
GRID, MUTED = "#d9d9d9", "#6b6b6b"

LEN_BINS = ["0", "1", "2", "3", "4", "5+"]
F1_OFFSETS = ["+1", "+37", "+64", "+128"]
F2_OFFSETS = ["+1", "+4", "+16", "+37", "+64", "+128"]
F2_SUB = {"+1": "odd", "+4": "2$^2$", "+16": "2$^4$", "+37": "odd", "+64": "2$^6$", "+128": "2$^7$"}
F2_SERIES = [  # (metric key, label, color, linestyle, marker) -- marker differs per colour so
    ("Frameshift indel, 1 bp", "Frameshift (1-bp)", ORANGE, "-", "o"),   # identity is never
    ("Benign indel, 1 bp", "Benign indel (1-bp)", GREEN, "-", "s"),      # carried by colour
    ("Frameshift indel", "Frameshift indel", ORANGE, ":", "o"),          # alone: the orange/
    ("Benign indel", "Benign indel", GREEN, ":", "s"),                   # green pair is only
]                                                                        # dE 7.3 under protan

# published figure-3 bar heights, read off ../figures/repr.png (see module docstring)
PUBLISHED_F3 = {1: (266, 4.18, 4.39, 1.08), 4: (20, 4.40, 4.86, 1.40)}
F3_BARS = [("left $\\rightarrow$ right aligned", INK), ("window shift only", BLUE),
           ("stitching only (same window)", ORANGE)]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=10)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_color(INK)


def metrics(pred: str) -> dict:
    """Run the project's own evaluate.py so no statistic is reimplemented here."""
    out = f"/tmp/_mf_{os.path.basename(pred)}.json"
    subprocess.run([sys.executable, f"{BENCH}/evaluate.py", "--pred", pred,
                    "--normalize", "none", "--json", out],
                   check=True, stdout=subprocess.DEVNULL)
    return json.load(open(out))


# --------------------------------------------------------------------------- figure 1
def fig_len_phase(M: dict, tag: str, path: str) -> dict:
    panels = ["Pathogenic indel", "Benign indel"]
    grid, ns = {}, {}
    for p in panels:
        d = M["len_x_offset_median_abs_change"][p]
        grid[p] = np.array([[d.get(b, {}).get(o, np.nan) for o in F1_OFFSETS] for b in LEN_BINS])
        ns[p] = [d.get(b, {}).get("n", 0) for b in LEN_BINS]
    vmax = float(np.nanmax(np.concatenate([grid[p] for p in panels])))

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.9))
    for ax, p in zip(axes, panels):
        G = grid[p]
        ax.imshow(G, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        for i in range(G.shape[0]):
            for j in range(G.shape[1]):
                if np.isfinite(G[i, j]):
                    ax.text(j, i, f"{G[i, j]:.2f}", ha="center", va="center", fontsize=11,
                            color="white" if G[i, j] > 0.55 * vmax else INK)
        ax.set_xticks(range(len(F1_OFFSETS)), F1_OFFSETS, fontsize=12)
        ax.set_yticks(range(len(LEN_BINS)),
                      [f"{b} (n={n})" for b, n in zip(LEN_BINS, ns[p])], fontsize=11)
        ax.set_title(p.replace("indel", "indels"), fontsize=14, color=INK, pad=10)
        ax.set_xlabel("offset (bp)", fontsize=12, color=INK)
        ax.tick_params(length=0, colors=MUTED)
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            t.set_color(INK)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("|length change| (bp)", fontsize=12, color=INK)
    fig.suptitle(f"median |change| vs offset 0   —   {tag}", fontsize=11, color=MUTED, y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {p: dict(zip(F1_OFFSETS, grid[p][1])) for p in panels}   # the |dlen|=1 row


# --------------------------------------------------------------------------- figure 2
def fig_parity(M: dict, tag: str, path: str) -> dict:
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    ax.axhline(0, color=GRID, lw=1.2, zorder=1)
    x = np.arange(len(F2_OFFSETS))
    vals = {}
    for key, lab, col, ls, mk in F2_SERIES:
        y = [M["offset_agreement"].get(key, {}).get(o, {}).get("spearman", np.nan)
             for o in F2_OFFSETS]
        vals[lab] = dict(zip(F2_OFFSETS, y))
        thick = ls == "-"
        ax.plot(x, y, ls, color=col, lw=2.4 if thick else 1.6, marker=mk,
                ms=8 if thick else 6, mec=col, mfc=col if thick else "white",
                mew=1.6, label=lab, zorder=3, clip_on=False)
    ax.set_xticks(x, [f"{o}\n{F2_SUB[o]}" for o in F2_OFFSETS], fontsize=12)
    ax.set_xlim(-0.25, len(F2_OFFSETS) - 0.75)
    ax.set_ylim(-0.8, 1.05)
    ax.set_xlabel("window offset", fontsize=13, color=INK, labelpad=6)
    ax.set_ylabel("RNA-seq Spearman with phase 0", fontsize=12, color=INK)
    ax.legend(frameon=False, fontsize=11, loc="lower right", labelcolor=INK)
    style(ax)
    ax.set_title(tag, fontsize=11, color=MUTED, loc="left", pad=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return vals


# --------------------------------------------------------------------------- figure 3
def change(A: np.ndarray, B: np.ndarray, mad: np.ndarray) -> np.ndarray:
    """The benchmark's per-call context change: median over tracks of |B - A| / MAD."""
    return np.nanmedian(np.abs(B - A) / mad, axis=-1)


def boot_ci(v: np.ndarray, floor: float, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = np.median(v[rng.integers(0, len(v), (n, len(v)))], axis=1) / floor
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def f3_from_tracks(npz: str) -> tuple[dict, float]:
    """Recompute the representation bars from per-track vectors (API arm only)."""
    z = np.load(npz, allow_pickle=True)
    X = {int(c): x.astype(np.float64) for c, x in zip(z["call_id"], z["X"])}
    mad = np.load(f"{BENCH}/alphagenome/rna_seq_brca1_tracks.npz",
                  allow_pickle=True)["mad"].astype(np.float64)
    C = pd.read_csv(f"{BENCH}/data/calls.tsv", sep="\t")
    cid = {(c, v): i for c, v, i in zip(C.condition, C.var_idx, C.call_id)}
    pos = {(c, v): p for c, v, p in zip(C.condition, C.var_idx, C.pos)}
    vids = sorted({v for (c, v) in cid if c == "right_plus"})

    def vec(cond, v):
        return X.get(cid.get((cond, v)))

    # this arm's own floor: median change between offset 0 and offset +128 on the same panel
    f = [change(a, b, mad) for v in vids
         if (a := vec("offset0", v)) is not None and (b := vec("offset128", v)) is not None]
    floor = float(np.median(f))

    out = {}
    for k in (1, 4):
        rows = []
        for v in vids:
            if pos.get(("right_plus", v), 0) - pos.get(("offset0", v), 0) != k:
                continue
            l0, lk, rt = vec("offset0", v), vec(f"offset{k}", v), vec("right_plus", v)
            if l0 is None or lk is None or rt is None:
                continue
            rows.append((change(l0, rt, mad), change(l0, lk, mad), change(lk, rt, mad)))
        if len(rows) < 5:
            continue
        A = np.array(rows)
        out[k] = {"n": len(A),
                  "bars": [float(np.median(A[:, j]) / floor) for j in range(3)],
                  "ci": [boot_ci(A[:, j], floor) for j in range(3)]}
    return out, floor


def fig_repr(data: dict, floor: float | None, tag: str, path: str, published: bool) -> dict:
    ks = sorted(data)
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    w, xs = 0.26, np.arange(len(ks))
    ax.axhline(1.0, color=MUTED, ls="--", lw=1.2, zorder=1)
    ax.text(len(ks) - 0.42, 1.06, "floor", fontsize=10, color=MUTED, ha="left")
    top = max(max(d["ci"][j][1] if d["ci"] else d["bars"][j] for j in range(3))
              for d in data.values())
    for j, (lab, col) in enumerate(F3_BARS):
        h = [data[k]["bars"][j] for k in ks]
        ax.bar(xs + (j - 1) * w, h, w * 0.92, color=col, label=lab, zorder=3)
        if not published:
            lo = [data[k]["bars"][j] - data[k]["ci"][j][0] for k in ks]
            hi = [data[k]["ci"][j][1] - data[k]["bars"][j] for k in ks]
            ax.errorbar(xs + (j - 1) * w, h, yerr=[lo, hi], fmt="none",
                        ecolor=INK, elinewidth=1.6, capsize=0, zorder=4)
        for xi, v in zip(xs + (j - 1) * w, h):      # a bar at ~0 is otherwise invisible
            if v < 0.08 * top:
                ax.annotate(f"{v:.3f}", (xi, v), textcoords="offset points", xytext=(0, 5),
                            ha="center", fontsize=9, color=col, fontweight="bold", zorder=5)
    ax.set_xticks(xs, [f"shift k={k} bp\n(n={data[k]['n']})" for k in ks], fontsize=12)
    ax.set_ylabel("change / floor (median indel)", fontsize=12, color=INK)
    ax.set_xlim(-0.55, len(ks) - 0.45)
    ax.set_ylim(0, top * 1.12)
    ax.legend(frameon=False, fontsize=10.5, loc="lower left", bbox_to_anchor=(0, 1.04),
              ncol=3, columnspacing=1.4, handlelength=1.3, labelcolor=INK)
    style(ax)
    sub = tag + ("   (published bar heights; not recomputable from the export)" if published
                 else f"   (floor = {floor:.4f})")
    ax.set_title(sub, fontsize=10.5, color=MUTED, loc="left", pad=34)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {k: data[k]["bars"] for k in ks}


# --------------------------------------------------------------------------- driver
ARMS = {"local": (f"{BENCH}/alphagenome/predictions_rna.tsv", "local (all-folds weights)"),
        "api": (f"{HERE}/results/predictions_rna_api.tsv", "hosted API")}


def build(arm: str) -> dict:
    pred, tag = ARMS[arm]
    os.makedirs(FIGS, exist_ok=True)
    M = metrics(pred)
    got = {"len_phase": fig_len_phase(M, tag, f"{FIGS}/len_phase_{arm}.png"),
           "parity": fig_parity(M, tag, f"{FIGS}/parity_{arm}.png")}
    npz = f"{HERE}/results/tracks_api.npz"
    if arm == "api" and os.path.exists(npz):
        d, floor = f3_from_tracks(npz)
        got["repr"] = fig_repr(d, floor, tag, f"{FIGS}/repr_{arm}.png", published=False)
    elif arm == "local":
        d = {k: {"n": v[0], "bars": list(v[1:]), "ci": None} for k, v in PUBLISHED_F3.items()}
        got["repr"] = fig_repr(d, None, tag, f"{FIGS}/repr_{arm}.png", published=True)
    else:
        print("  (figure 3 skipped: run run_tracks.py first)")
    print(f"[{arm}] wrote " + ", ".join(sorted(os.path.basename(p) for p in
          [f"{FIGS}/{n}_{arm}.png" for n in ("len_phase", "parity", "repr")]
          if os.path.exists(p))))
    return got


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["local", "api", "both"], default="both")
    ap.add_argument("--check", action="store_true",
                    help="print the local redraw next to the published panel values")
    a = ap.parse_args()

    arms = ["local", "api"] if a.arm == "both" else [a.arm]
    got = {arm: build(arm) for arm in arms}

    if a.check and "local" in got:
        pub1 = {"Pathogenic indel": [1.77, 1.75, 0.12, 0.06],
                "Benign indel": [1.68, 1.64, 0.11, 0.07]}
        print("\nfigure 1, |dlen|=1 row -- redraw vs published PNG")
        for p, v in pub1.items():
            mine = [got["local"]["len_phase"][p][o] for o in F1_OFFSETS]
            ok = all(abs(x - y) < 0.006 for x, y in zip(mine, v))
            print(f"  {p:20s} {['%.2f' % x for x in mine]} vs {v}  {'MATCH' if ok else 'DIFFER'}")
        pub2 = [-0.65, 0.34, 0.97, -0.36, 0.98, 1.00]
        mine = [got["local"]["parity"]["Frameshift (1-bp)"][o] for o in F2_OFFSETS]
        ok = all(abs(x - y) < 0.006 for x, y in zip(mine, pub2))
        print("\nfigure 2, Frameshift (1-bp) -- redraw vs published PNG")
        print(f"  {['%.2f' % x for x in mine]} vs {pub2}  {'MATCH' if ok else 'DIFFER'}")

    if len(arms) == 2 and "repr" in got.get("api", {}):
        print("\nfigure 3 bars (change / that arm's own floor)")
        print(f"  {'':12s}{'L->R':>8}{'shift':>8}{'stitch':>8}")
        for k in sorted(got["api"]["repr"]):
            pub = PUBLISHED_F3.get(k)
            print(f"  k={k} published" + "".join(f"{v:8.2f}" for v in pub[1:]) if pub else "")
            print(f"  k={k} hosted   " + "".join(f"{v:8.2f}" for v in got["api"]["repr"][k]))


if __name__ == "__main__":
    main()
