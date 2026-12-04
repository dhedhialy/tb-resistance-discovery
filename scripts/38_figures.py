"""
Figures for the RNAP epistasis manuscript.

fig1  study design and case-case enrichment
fig2  single-variant priors are at chance
fig3  spatial clustering of enriched residues
fig4  hotspot architecture and model benchmark
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.spatial.distance import pdist

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "analysis", "results", "rigorous")
STRUCT = os.path.join(BASE, "data", "structures")
FIG = os.path.join(BASE, "davidson", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})

HOT_COLORS = {"H1": "#c0392b", "H2": "#e67e22", "H3": "#2980b9", "H4": "#27ae60",
              "H5": "#8e44ad", "H6": "#16a085", "H7": "#d35400", "H8": "#7f8c8d"}

KNOWN = ["V483G", "I491V", "I491T", "V483A", "N698S", "D485N", "D485Y", "F452S",
         "T187A", "P1040R", "E1092D", "G332S"]


def load_all():
    v = pd.read_csv(os.path.join(RES, "rpoabc_variants.csv"))
    hot = json.load(open(os.path.join(RES, "epistasis_hotspots.json")))
    bench = json.load(open(os.path.join(RES, "epistasis_benchmark.json"))) \
        if os.path.exists(os.path.join(RES, "epistasis_benchmark.json")) else None
    gpf = json.load(open(os.path.join(RES, "gat_per_variant.json"))) \
        if os.path.exists(os.path.join(RES, "gat_per_variant.json")) else None
    nodes = pd.read_csv(os.path.join(STRUCT, "rpoabc_iface.csv"))
    return v, hot, bench, gpf, nodes


def fig1(v, hot):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 1.4]})

    # panel A: cohort flow
    a = ax[0]; a.axis("off")
    steps = [
        ("41,770 isolates with a nonsynonymous\nrpoA/rpoB/rpoC variant", 0.90),
        ("10,933 S450L-only cases", 0.62),
        ("7,662 other-genotype controls", 0.62),
        ("125 candidate variants (≥10 carriers)", 0.34),
        ("95 S450L-specific variants\n(OR ≥ 2, p < 0.01)", 0.08),
    ]
    a.text(0.02, 0.98, "A", fontsize=11, fontweight="bold", va="top")
    a.annotate("", xy=(0.5, 0.70), xytext=(0.5, 0.82), arrowprops=dict(arrowstyle="->", lw=0.8))
    a.text(0.5, 0.92, steps[0][0], ha="center", va="center", fontsize=7)
    a.text(0.22, 0.64, "10,933\nS450L-only\ncases", ha="center", va="center", fontsize=7)
    a.text(0.78, 0.64, "7,662\nother-genotype\ncontrols", ha="center", va="center", fontsize=7)
    a.annotate("", xy=(0.5, 0.42), xytext=(0.22, 0.54), arrowprops=dict(arrowstyle="->", lw=0.8))
    a.annotate("", xy=(0.5, 0.42), xytext=(0.78, 0.54), arrowprops=dict(arrowstyle="->", lw=0.8))
    a.text(0.5, 0.38, steps[3][0], ha="center", va="center", fontsize=7)
    a.annotate("", xy=(0.5, 0.16), xytext=(0.5, 0.30), arrowprops=dict(arrowstyle="->", lw=0.8))
    a.text(0.5, 0.10, steps[4][0], ha="center", va="center", fontsize=7)
    a.set_xlim(0, 1); a.set_ylim(0, 1)

    # panel B: volcano
    b = ax[1]
    b.scatter(np.log2(v[v.label == 0].odds_ratio), -np.log10(v[v.label == 0].fisher_p),
              s=10, c="#bdc3c7", edgecolor="none", label="not enriched")
    b.scatter(np.log2(v[v.label == 1].odds_ratio), -np.log10(v[v.label == 1].fisher_p),
              s=14, c="#c0392b", edgecolor="none", label="S450L-specific")
    for m in KNOWN:
        r = v[v.mutation == m]
        if len(r):
            r = r.iloc[0]
            b.annotate(m, (np.log2(r.odds_ratio), -np.log10(r.fisher_p)),
                       fontsize=5.5, xytext=(2, 2), textcoords="offset points")
    b.axvline(1, ls=":", lw=0.6, c="k"); b.axhline(2, ls=":", lw=0.6, c="k")
    b.set_xlabel("log$_2$ odds ratio (S450L vs other genotypes)")
    b.set_ylabel("−log$_{10}$ Fisher p")
    b.legend(frameon=False, fontsize=6, loc="upper left")
    b.text(-0.16, 1.02, "B", transform=b.transAxes, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_case_case.pdf"), dpi=300)
    fig.savefig(os.path.join(FIG, "fig1_case_case.png"), dpi=300)
    plt.close(fig)


def fig2(v, bench, gpf):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1, 1.3]})
    a = ax[0]
    names, vals, los, his, cols = [], [], [], [], []
    if bench:
        for k, lab, c in [("prior", "ESM-2 prior", "#7f8c8d"),
                          ("additive", "Additive MLP", "#95a5a6"),
                          ("gat", "Distance-gated GAT", "#c0392b")]:
            if k in bench["models"]:
                m = bench["models"][k]
                names.append(lab); vals.append(m["auroc"])
                los.append(m["auroc"] - m["auroc_ci"][0]); his.append(m["auroc_ci"][1] - m["auroc"])
                cols.append(c)
    if gpf:
        names.append("Per-variant GAT"); vals.append(gpf["auroc"])
        los.append(gpf["auroc"] - gpf["auroc_ci"][0]); his.append(gpf["auroc_ci"][1] - gpf["auroc"])
        cols.append("#e67e22")
    x = np.arange(len(names))
    a.bar(x, vals, color=cols, width=0.65, edgecolor="none")
    a.errorbar(x, vals, yerr=[los, his], fmt="none", ecolor="k", capsize=2, lw=0.8)
    a.axhline(0.5, ls="--", lw=0.8, c="k")
    a.set_xticks(x); a.set_xticklabels(names, rotation=20, ha="right", fontsize=6.5)
    a.set_ylim(0.35, 0.72); a.set_ylabel("AUROC (position-held-out)")
    a.text(-0.18, 1.02, "A", transform=a.transAxes, fontsize=11, fontweight="bold")
    a.text(0.02, 0.95, "chance", transform=a.transAxes, fontsize=6, va="top")

    # panel B: prior percentile of known compensators
    b = ax[1]
    v = v.copy()
    v["pct"] = v.esm_prior.rank(pct=True) * 100
    known = v[v.mutation.isin(KNOWN)].sort_values("pct")
    b.scatter(known.pct, np.arange(len(known)), s=18, c="#c0392b", zorder=3)
    for i, r in enumerate(known.itertuples()):
        b.text(r.pct + 1.5, i, r.mutation, va="center", fontsize=5.8)
    b.axvline(50, ls="--", lw=0.8, c="k")
    b.set_xlim(0, 115); b.set_ylim(-1, len(known))
    b.set_yticks([]); b.set_xlabel("ESM-2 prior percentile")
    b.set_title("literature-named compensators", fontsize=7)
    b.text(-0.10, 1.02, "B", transform=b.transAxes, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_prior_fails.pdf"), dpi=300)
    fig.savefig(os.path.join(FIG, "fig2_prior_fails.png"), dpi=300)
    plt.close(fig)


def fig3(hot, nodes):
    fig = plt.figure(figsize=(7.2, 3.2))
    a = fig.add_subplot(1, 2, 1)
    # null distributions reconstructed analytically from stored summaries is not
    # possible; plot observed vs null mean +/- sd as a dot plot
    genes = ["rpoA", "rpoC"]
    for i, g in enumerate(genes):
        t = hot["clustering_tests"][g]
        a.errorbar(i, t["null_mean"], yerr=t["null_sd"], fmt="o", ms=5, c="#7f8c8d",
                   capsize=3, label="random residues" if i == 0 else None)
        a.scatter(i, t["observed_mean_pairwise_A"], s=70, c="#c0392b", zorder=3,
                  label="enriched residues" if i == 0 else None)
        a.text(i + 0.08, t["observed_mean_pairwise_A"], "p = %.4f" % t["p"], fontsize=6.5,
               va="center")
    a.set_xticks(range(len(genes))); a.set_xticklabels(["rpoA", "rpoC"])
    a.set_ylabel("mean pairwise C$_\\alpha$ distance (Å)")
    a.set_xlim(-0.5, 1.7); a.legend(frameon=False, fontsize=6, loc="upper left")
    a.text(-0.16, 1.02, "A", transform=a.transAxes, fontsize=11, fontweight="bold")

    # 3D structure, two views
    for j, (elev, azim) in enumerate([(18, -60), (18, 60)]):
        b = fig.add_subplot(1, 2, 2, projection="3d") if j == 0 else None
        if j == 0:
            ax3 = b
            n = nodes.dropna(subset=["x"])
            ax3.scatter(n.x, n.y, n.z, s=1, c="#d5d8dc", depthshade=False)
            for c in hot["clusters"]:
                if c["hotspot_id"] not in {"H1", "H2", "H3", "H4"}:
                    continue
                s = n[(n.gene == c["gene"]) & (n.residue_pos.isin(c["residues"]))]
                ax3.scatter(s.x, s.y, s.z, s=22, c=HOT_COLORS[c["hotspot_id"]],
                            depthshade=False, label=c["hotspot_id"])
            ax3.view_init(elev=elev, azim=azim)
            ax3.set_axis_off()
            ax3.legend(frameon=False, fontsize=5.5, loc="upper left", ncol=2,
                       handletextpad=0.1, columnspacing=0.4)
            ax3.text2D(-0.05, 0.98, "B", transform=ax3.transAxes, fontsize=11,
                       fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_clustering.pdf"), dpi=300)
    fig.savefig(os.path.join(FIG, "fig3_clustering.png"), dpi=300)
    plt.close(fig)


def fig4(hot):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.5, 1]})
    a = ax[0]
    # linear maps: one tick per enriched residue (not a min-max bar, which
    # would span the whole subunit for two-residue clusters at distant positions)
    rows = [("rpoA", 347), ("rpoC", 1316)]
    for i, (g, L) in enumerate(rows):
        a.plot([0, L], [i, i], c="#e5e8e8", lw=4, solid_capstyle="butt", zorder=1)
        for c in hot["clusters"]:
            if c["gene"] != g or c["hotspot_id"] not in HOT_COLORS:
                continue
            for pos in c["residues"]:
                a.plot([pos, pos], [i - 0.14, i + 0.14],
                       c=HOT_COLORS[c["hotspot_id"]], lw=1.6, zorder=3)
            if c["hotspot_id"] in {"H1", "H2", "H3", "H4"}:
                a.text(np.median(c["residues"]), i + 0.20, c["hotspot_id"], ha="center",
                       fontsize=6.5, color=HOT_COLORS[c["hotspot_id"]], fontweight="bold")
    a.set_yticks([0, 1]); a.set_yticklabels(["rpoA (347 aa)", "rpoC (1316 aa)"])
    a.set_xlabel("residue position"); a.set_ylim(-0.5, 1.6)
    a.text(-0.12, 1.02, "A", transform=a.transAxes, fontsize=11, fontweight="bold")

    # forest plot: four major hotspots
    b = ax[1]
    cs = [c for c in hot["clusters"] if c["hotspot_id"] in {"H1", "H2", "H3", "H4"}]
    cs = sorted(cs, key=lambda c: c["odds_ratio"])
    y = np.arange(len(cs))
    b.scatter([c["odds_ratio"] for c in cs], y,
              c=[HOT_COLORS[c["hotspot_id"]] for c in cs], s=28, zorder=3)
    for i, c in enumerate(cs):
        b.plot([1, c["odds_ratio"]], [i, i], c="#bdc3c7", lw=0.6, zorder=1)
    b.set_xscale("log"); b.axvline(1, ls="--", lw=0.7, c="k")
    b.set_yticks(y)
    b.set_yticklabels(["%s (%s, %d res)" % (c["hotspot_id"], c["gene"], c["n_residues"])
                       for c in cs], fontsize=6)
    b.set_xlabel("hotspot odds ratio (log scale)")
    b.text(-0.22, 1.02, "B", transform=b.transAxes, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_hotspots.pdf"), dpi=300)
    fig.savefig(os.path.join(FIG, "fig4_hotspots.png"), dpi=300)
    plt.close(fig)


def main():
    v, hot, bench, gpf, nodes = load_all()
    fig1(v, hot)
    fig2(v, bench, gpf)
    fig3(hot, nodes)
    fig4(hot)
    print("wrote figures to", FIG)


if __name__ == "__main__":
    main()
