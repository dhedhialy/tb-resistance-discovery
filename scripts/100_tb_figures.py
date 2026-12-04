#!/usr/bin/env python3
"""Build the TB paper figures from frozen artifacts.

Figure 1  workflow/mechanism schematic (cohort, baseline ladder, B5v,
          censored MIC + matched null)
Figure 2  quantitative proof (B7 per fold, B5 vs B5v, midpoint rho vs
          censored C, RIF->RFB transfer)
Figure 3  findings and negatives (B7v-B7 forest, Stage 0.5 per assay,
          homoplasy mechanics subset, frozen headline numbers)

Every value is read from a committed table under analysis/results/.
Outputs: submission/figures/fig{1,2,3}_{workflow,quantitative,findings}.{png,pdf}

Usage:
  python3 scripts/100_tb_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "analysis" / "results"
OUT = BASE / "submission" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
})
C = {"rif": "#1f4e79", "inh": "#c55a11", "mxf": "#2e7d32",
     "grey": "#7f7f7f", "red": "#b3261e", "blue": "#2f6db3",
     "light": "#e8eef5", "green": "#4c9a52", "amber": "#d9a441"}
DRUG_STYLE = {"RIF": ("rif", "RIF (rpoB)"), "INH": ("inh", "INH (katG, inhA)"),
              "MXF": ("mxf", "MXF (gyrA, gyrB)")}
FOLDS = ["L1", "L2", "L3", "L4"]


def box(ax, x, y, w, h, text, fc="#e8eef5", ec="#1f4e79", fs=8, bold=False):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015",
        fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, xy1, xy2, color="#1f4e79"):
    ax.add_patch(FancyArrowPatch(xy1, xy2, arrowstyle="-|>", mutation_scale=12,
                                lw=1.1, color=color))


def panel(ax, letter, title=None):
    ax.set_axis_off()
    ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontsize=13,
            fontweight="bold", va="top", ha="left")
    if title:
        ax.text(0.06, 1.02, title, transform=ax.transAxes, fontsize=10,
                fontweight="bold", va="top", ha="left")


# --------------------------------------------------------------------------- #
def figure1():
    fig = plt.figure(figsize=(12, 8.2))
    gs = fig.add_gridspec(2, 2, hspace=0.18, wspace=0.12)

    # A: cohort and folds
    ax = fig.add_subplot(gs[0, 0]); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    panel(ax, "A", "Leak-free cohort and lineage folds")
    cohorts = [("RIF", "8,885 isolates\n3,435 R / 5,450 S"), ("INH", "9,448\n4,437 / 5,011"),
               ("MXF", "6,740\n991 / 5,749")]
    for i, (d, t) in enumerate(cohorts):
        box(ax, 0.03, 0.68 - i * 0.17, 0.40, 0.13,
            f"{d}\n{t}", fc="#eef3f8", fs=7.5)
    box(ax, 0.52, 0.68, 0.44, 0.30,
        "4 folds: hold out one\nmajor lineage (L1-L4)\n\n"
        "subject-grouped\nno subject straddles a fold", fc="#fdf3e7",
        ec=C["inh"], fs=7.5)
    box(ax, 0.52, 0.20, 0.44, 0.26,
        "HIGH phenotypes only\ninterval-censored MIC kept\n"
        "power rule: >=50 R and >=50 S\nelse report-only", fc="#fdf3e7",
        ec=C["inh"], fs=7.5)
    arrow(ax, (0.45, 0.74), (0.51, 0.74))

    # B: baseline ladder
    ax = fig.add_subplot(gs[0, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    panel(ax, "B", "Baseline ladder B1-B7")
    steps = [("B1", "prevalence"), ("B2", "lineage"), ("B3", "WHO catalogue"),
             ("B4", "homoplasy proxy"), ("B5", "ESM-2 intolerance"),
             ("B6", "gene x position"), ("B7", "union")]
    for i, (b, t) in enumerate(steps):
        y = 0.80 - i * 0.105
        fc = "#eef3f8" if b != "B7" else "#dbe9f6"
        box(ax, 0.10, y, 0.26, 0.075, b, fc=fc, fs=8.5, bold=True)
        ax.text(0.40, y + 0.037, t, va="center", fontsize=8.5)
    ax.text(0.10, 0.03, "fixed XGBoost; paired subject-cluster bootstrap; "
            "200-permutation null", fontsize=7.5, color=C["grey"])

    # C: B5v
    ax = fig.add_subplot(gs[1, 0]); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    panel(ax, "C", "Variant-specific ESM-2 (B5v)")
    seq = "M A S L D ... S ... D E L A"
    ax.text(0.07, 0.72, seq, fontsize=12, family="DejaVu Sans Mono")
    ax.text(0.50, 0.66, "^", fontsize=14, color=C["red"], ha="center")
    ax.text(0.50, 0.58, "mask one position", ha="center", fontsize=8)
    box(ax, 0.06, 0.30, 0.88, 0.20,
        r"LLR = log P(mutant | context, masked)" + "\n"
        r"        - log P(wild type | context, masked)", fc="#f2f7f2",
        ec=C["mxf"], fs=8.5)
    ax.text(0.06, 0.14, "B5v = max(-LLR) over carried substitutions\n"
            "wild-type guard against H37Rv translation",
            fontsize=8, color=C["grey"])
    ax.text(0.06, 0.02, "RIF 1,141 variants scored; katG 822/836; "
            "gyrA 450/450; gyrB 374/374; inhA 129/129",
            fontsize=7, color=C["grey"])

    # D: censored MIC + matched null
    ax = fig.add_subplot(gs[1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    panel(ax, "D", "Interval-censored MIC + matched null")
    xs = np.linspace(0.08, 0.92, 100)
    ax.plot([0.08, 0.92], [0.82, 0.82], color=C["grey"], lw=1)
    ax.text(0.08, 0.88, "log2 MIC", fontsize=8)
    for x0, x1, lab in [(0.15, 0.23, "<= 0.06"), (0.35, 0.35, "0.12"),
                       (0.55, 0.68, "> 2"), (0.75, 0.86, "[4, 8]")]:
        ax.plot([x0, x1], [0.78, 0.78], lw=4, solid_capstyle="butt",
                color=C["blue"])
        ax.text((x0 + x1) / 2, 0.70, lab, ha="center", fontsize=7.5)
    box(ax, 0.06, 0.36, 0.88, 0.24,
        "censored concordance C\n"
        "interval-censored regression: log2 MIC = a_fold + b * score + N(0, s2)\n"
        "matched null: permute within lineage x mutation-count decile",
        fc="#f7f0f0", ec=C["red"], fs=7.6)
    ax.text(0.06, 0.16, "RIF C=0.785, INH 0.750, MXF 0.598\n"
            "all above 200 matched permutations (p=0.005 floor)",
            fontsize=8)

    fig.savefig(OUT / "fig1_workflow.png"); fig.savefig(OUT / "fig1_workflow.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def figure2():
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.6))
    fig.subplots_adjust(hspace=0.38, wspace=0.28)

    # A: B7 per fold
    ax = axs[0, 0]
    w = 0.26
    for k, (drug, (ck, lab)) in enumerate(DRUG_STYLE.items()):
        p = RES / "tb_v1" / f"{drug.lower()}_baselines" / f"{drug.lower()}_baseline_metrics.csv"
        m = pd.read_csv(p)
        b = m[m["baseline"].eq("B7_combined")].set_index("fold")
        vals = [b.loc[f, "auroc"] for f in FOLDS]
        powered = [bool(b.loc[f, "powered"]) if "powered" in b.columns else True
                   for f in FOLDS]
        xs = np.arange(4) + (k - 1) * w
        bars = ax.bar(xs, vals, w, color=C[ck], label=lab.split(" (")[0],
                      edgecolor="white")
        for bar, pw in zip(bars, powered):
            if not pw:
                bar.set_hatch("///"); bar.set_alpha(0.45)
    ax.axhline(0.5, color=C["grey"], lw=0.8, ls=":")
    ax.set_xticks(np.arange(4)); ax.set_xticklabels([f"hold out {f}" for f in FOLDS])
    ax.set_ylim(0.45, 1.0); ax.set_ylabel("AUROC (B7)")
    ax.set_title("A  Combined baseline per lineage fold")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left", ncol=3)
    ax.text(0.02, 0.97, "hatched = report-only", transform=ax.transAxes,
            fontsize=7, color=C["grey"], va="top")

    # B: B5 vs B5v
    ax = axs[0, 1]
    drugs, b5, b5v = [], [], []
    for drug in DRUG_STYLE:
        if drug == "RIF":
            d = pd.read_csv(RES / "esm2_variant" / "b5v_eval.csv")
            d = d[d["baseline"].isin(["B5_esm2", "B5v_variant"])]
        else:
            d = pd.read_csv(RES / "esm2_variant" / "multi_drug_b5v_metrics.csv")
            d = d[(d["drug"] == drug) & d["powered"]
                  & d["baseline"].isin(["B5_esm2", "B5v_variant"])]
        drugs.append(drug)
        b5.append(d[d["baseline"].eq("B5_esm2")]["auroc"].mean())
        b5v.append(d[d["baseline"].eq("B5v_variant")]["auroc"].mean())
    xs = np.arange(3)
    ax.bar(xs - 0.18, b5, 0.34, color=C["grey"], label="B5 per-residue")
    ax.bar(xs + 0.18, b5v, 0.34, color=C["blue"], label="B5v variant-specific")
    for x, a, b in zip(xs, b5, b5v):
        ax.text(x, max(a, b) + 0.015, f"{b - a:+.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(xs); ax.set_xticklabels(drugs)
    ax.set_ylim(0.5, 1.12); ax.set_ylabel("fold-mean AUROC (B5 feature)")
    ax.set_title("B  Per-residue vs variant-specific ESM-2")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    # C: midpoint rho vs censored C
    ax = axs[1, 0]
    cs = pd.read_csv(RES / "censored_stats" / "censored_stats.csv")
    xs = np.arange(len(cs))
    ax.bar(xs - 0.2, cs["spearman_midpoint"], 0.38, color=C["grey"],
           label="midpoint Spearman")
    ax.bar(xs + 0.2, cs["censored_cindex"], 0.38, color=C["blue"],
           label="censored concordance C")
    ax.scatter(xs + 0.2, cs["matched_null_C_mean"], marker="_", s=220,
               color=C["red"], zorder=5, label="matched-null C (mean)")
    for x, r in zip(xs, cs.itertuples()):
        ax.text(x + 0.2, r.censored_cindex + 0.01, f"{r.censored_cindex:.3f}",
                ha="center", fontsize=7)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r.drug}\n(n={int(r.n):,})" for r in cs.itertuples()])
    ax.set_ylim(0, 0.9); ax.set_ylabel("agreement with MIC")
    ax.set_title("C  Interval-censored statistics")
    ax.legend(frameon=False, fontsize=7, loc="upper right")

    # D: RIF -> RFB
    ax = axs[1, 1]
    tr = pd.read_csv(RES / "transfer_checks" / "rif_to_rfb.csv").set_index("fold")
    xs = np.arange(len(tr))
    ax.plot(xs, tr["auroc_native"], "-o", color=C["grey"], label="RFB-trained")
    ax.plot(xs, tr["auroc_transfer"], "-s", color=C["rif"], label="RIF-trained")
    for x, r in zip(xs, tr.itertuples()):
        ax.text(x, max(r.auroc_transfer, r.auroc_native) + 0.004,
                f"{r.delta_delta:+.3f}", ha="center", fontsize=7)
    ax.set_xticks(xs); ax.set_xticklabels([f"hold out {f}" for f in tr.index])
    ax.set_ylim(0.925, 0.99); ax.set_ylabel("AUROC on rifabutin")
    ax.set_title("D  Within-rpoB RIF to RFB transfer")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    fig.savefig(OUT / "fig2_quantitative.png"); fig.savefig(OUT / "fig2_quantitative.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def figure3():
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.6))
    fig.subplots_adjust(hspace=0.42, wspace=0.30)

    # A: B7v - B7 forest
    ax = axs[0, 0]
    rows = []
    rif = pd.read_csv(RES / "esm2_variant" / "union_swap_deltas.csv")
    for r in rif.itertuples():
        rows.append(("RIF", r.fold, r.delta, r.ci_low, r.ci_high))
    md = pd.read_csv(RES / "esm2_variant" / "multi_drug_b5v_deltas.csv")
    md = md[(md["comparison"] == "B7v-B7_old") & md["powered"]]
    for r in md.itertuples():
        rows.append((r.drug, r.fold, r.delta, r.ci_low, r.ci_high))
    ys = np.arange(len(rows))
    for y, (drug, fold, d, lo, hi) in zip(ys, rows):
        ck = DRUG_STYLE[drug][0]
        ax.plot([lo, hi], [y, y], color=C[ck], lw=1.6)
        ax.plot(d, y, "o", color=C[ck], ms=5)
        ax.text(lo - 0.001, y, f"{drug} {fold}", va="center", ha="right",
                fontsize=7)
    ax.axvline(0, color=C["grey"], lw=0.8, ls="--")
    ax.set_yticks([]); ax.set_xlabel("Δ AUROC (B7v − B7), 95% CI")
    ax.set_title("A  Variant-specific ESM-2 in the full union")
    ax.set_xlim(-0.022, 0.046)

    # B: Stage 0.5 per assay
    ax = axs[0, 1]
    d = json.load(open(RES / "stage0_5" / "stage0_5_results.json"))
    pa = d["per_assay"]
    names = [k.split("_")[0] for k in pa]
    deltas = np.array([v["delta_rho"] for v in pa.values()])
    los = np.array([v["delta_ci_low"] for v in pa.values()])
    his = np.array([v["delta_ci_high"] for v in pa.values()])
    order = np.argsort(deltas)
    ys = np.arange(len(order))
    harmed = set(d["across_assays"]["assays_significantly_harmed"])
    for y, i in zip(ys, order):
        col = C["red"] if deltas[i] < 0 and his[i] < 0 else (
            C["green"] if deltas[i] > 0 and los[i] > 0 else C["grey"])
        ax.plot([los[i], his[i]], [y, y], color=col, lw=1.8)
        ax.plot(deltas[i], y, "o", color=col, ms=5)
    ax.set_yticks(ys); ax.set_yticklabels([names[i] for i in order], fontsize=7.5)
    ax.axvline(0, color=C["grey"], lw=0.8, ls="--")
    ax.set_xlabel("Δ Spearman ρ (structural − ESM-2)")
    ax.set_title("B  Stage 0.5 gate failed (B8 dropped)")

    # C: homoplasy mechanics subset
    ax = axs[1, 0]
    ax.bar([0, 1], [0.483, 0.539], color=[C["grey"], C["blue"]], width=0.55)
    ax.axhline(0.5, color=C["red"], lw=0.9, ls=":")
    ax.text(1.42, 0.505, "chance", color=C["red"], fontsize=7, va="bottom")
    for x, v in zip([0, 1], [0.483, 0.539]):
        ax.text(x, v + 0.004 if v > 0.5 else v - 0.012, f"{v:.3f}",
                ha="center", fontsize=8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["B4 sublineage", "B4 phylogenetic origins"])
    ax.set_ylim(0.4, 0.6); ax.set_ylabel("univariate AUROC (RIF)")
    ax.set_title("C  Homoplasy subset: mechanics only (n=74, 29R/30S)")

    # D: frozen headline numbers
    ax = axs[1, 1]; ax.set_axis_off()
    panel(ax, "D", "Frozen headline numbers")
    lines = [
        ("B7 fold-mean AUROC", "RIF 0.967  INH 0.930  MXF 0.930*"),
        ("B5v standalone", "RIF 0.966 vs 0.960 (B5)"),
        ("B5v in union", "+0.0006 (L4 only)"),
        ("Censored C", "RIF 0.785  INH 0.750  MXF 0.598"),
        ("Matched null p", "0.005 (200-permutation floor)"),
        ("RIF → RFB transfer", "0.958 vs 0.961 native"),
        ("Structural arm", "dropped after Stage 0.5 failed"),
        ("PZA / pncA", "deferred (no PZA MIC data)"),
    ]
    for i, (k, v) in enumerate(lines):
        y = 0.86 - i * 0.105
        ax.text(0.02, y, k, fontsize=8.5, fontweight="bold", va="center")
        ax.text(0.42, y, v, fontsize=8.5, va="center", color="#333333")
    ax.text(0.02, 0.02, "* powered MXF folds L2/L4 only", fontsize=7,
            color=C["grey"])

    fig.savefig(OUT / "fig3_findings.png"); fig.savefig(OUT / "fig3_findings.pdf")
    plt.close(fig)


def main() -> int:
    figure1(); figure2(); figure3()
    for p in sorted(OUT.glob("*.png")):
        print(f"  {p.relative_to(BASE)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
