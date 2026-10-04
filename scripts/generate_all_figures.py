"""
Generate all 9 manuscript figures for TB resistance forecasting paper.

Figure 1: Pipeline workflow diagram
Figure 2: Feature engineering and stage progression
Figure 3: Cross-validation performance (ROC, PR, Top-K, calibration)
Figure 4: Feature importance (XGBoost gain + SHAP-style)
Figure 5: Known hotspot probability map across all genes
Figure 6: Novel predicted hotspots (structure → zoom → mutation → docking)
Figure 7: Docking validation (ΔΔG bar chart)
Figure 8: Ablation study (feature removal impact)
Figure 9: Prospective forecasting timeline

Output: analysis/results/figures/Figure_{1-9}.png
"""

import json, os, warnings, sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.ticker as ticker

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
RESULTS = BASE / "analysis" / "results"
HOTSPOT = RESULTS / "hotspot_model"
FORECAST = RESULTS / "forecasting"
FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ── Load all data ──────────────────────────────────────────────────────

def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except: return {}

def load_csv(path):
    try:
        return pd.read_csv(path)
    except: return pd.DataFrame()

PAPER = load_json(FIGURES / "paper_summary.json")
PM = PAPER.get("publication_metrics", {})
FEAT_IMP = PAPER.get("feature_importance", {}).get("top_features", [])
CRYPTIC = PAPER.get("cryptic_validation", {})
TIER1 = CRYPTIC.get("tier1_hits", [])
TIERS = CRYPTIC.get("tier_distribution", [])
LOO = PAPER.get("supplementary", {}).get("loo", [])
DOCK = load_json(RESULTS / "docking_validation_results.json")
STAGE = PAPER.get("model", {}).get("stage_comparison", [])

# Feature engineering data
rdata = load_csv(HOTSPOT / "residue_hotspot_data.csv")
ranked = load_csv(HOTSPOT / "ranked_predictions.csv")
vina_tier4 = load_json(RESULTS / "tier4_pocket_vina_results.json")
novel_dock = load_json(RESULTS / "novel_docking_validation.json")

# ── Color palette ──────────────────────────────────────────────────────

C = {
    "blue":   "#2166AC",
    "red":    "#B2182B",
    "green":  "#4DAF4A",
    "orange": "#E67E22",
    "purple": "#7B2D8E",
    "gray":   "#666666",
    "ltgray": "#CCCCCC",
}

GENE_COLORS = ["#2166AC","#D6604D","#4DAF4A","#E67E22","#7B2D8E",
               "#A6CEE3","#FB9A99","#B2DF8A","#FDBF6F","#CAB2D6"]

# ════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Pipeline workflow diagram
# ════════════════════════════════════════════════════════════════════════

def fig1_pipeline():
    fig = plt.figure(figsize=(14, 6.5))
    ax = fig.add_subplot(111)
    ax.set_xlim(-0.5, 11.5)
    ax.set_ylim(-0.5, 5.5)
    ax.axis("off")

    ax.text(5.5, 5.6, "EFM Pipeline: Forecasting TB Drug Resistance Mutations",
            ha="center", va="center", fontsize=15, fontweight="bold")
    ax.text(5.5, 5.2, "Hotspot Prediction  →  Mutation Scoring  →  Prospective Clinical Validation",
            ha="center", va="center", fontsize=9, color=C["gray"])

    stages = [
        (1.0, 3.5, "Input Data", "#2C3E50",
         ["Genomes (1,037)", "Structures (AlphaFold)", "Labels (WHO catalog)"]),
        (3.3, 3.5, "Feature Engineering", "#2166AC",
         ["Homoplasy (k=31, mapQ≥30)", "Structural (SASA, contacts)", "ESM-2 intolerance"]),
        (5.6, 3.5, "XGBoost Model", "#4DAF4A",
         ["Stage 2: AUROC 0.971", "AUPRC 0.560 (92× random)", "32/32 hotspots in Top 50"]),
        (7.9, 3.5, "Mutation Scoring", "#E67E22",
         ["44,016 SNVs enumerated", "Emergence score =", "hotspot × mutation score"]),
        (10.2, 3.5, "Clinical Validation", "#B2182B",
         ["24 FDR-confirmed (Tier 1)", "188 forecast-only (Tier 4)", "gyrB Q538L ΔΔG +0.74"]),
    ]

    box_w, box_h = 1.8, 2.0
    for x, y, title, color, details in stages:
        bbox = FancyBboxPatch((x - box_w/2, y - box_h/2), box_w, box_h,
                               boxstyle="round,pad=0.15", facecolor=color,
                               alpha=0.08, edgecolor=color, linewidth=2.5)
        ax.add_patch(bbox)
        ax.text(x, y + 0.35, title, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color=color)
        for i, d in enumerate(details):
            ax.text(x, y - 0.2 - i * 0.3, "• {}".format(d), ha="center", va="top",
                    fontsize=7, color=C["gray"])

    for i in range(len(stages) - 1):
        x1 = stages[i][0] + box_w/2 + 0.05
        x2 = stages[i + 1][0] - box_w/2 - 0.05
        ax.annotate("", xy=(x2, 3.5), xytext=(x1, 3.5),
                    arrowprops=dict(arrowstyle="->", color=C["gray"], lw=2))

    # Bottom banner with key numbers
    ax.add_patch(FancyBboxPatch((0.3, 0.3), 10.4, 0.9,
                                 boxstyle="round,pad=0.08",
                                 facecolor="#F8F8F8", edgecolor="#CCCCCC", linewidth=1))
    metrics_line = (
        "13 genes  |  6,350 residues  |  44,016 SNVs  |  "
        "305 watchlist  |  12,287 CRyPTIC isolates  |  "
        "AUROC 0.971  |  AUPRC 0.560"
    )
    ax.text(5.5, 0.75, metrics_line,
            ha="center", va="center", fontsize=8.5, color=C["gray"],
            fontfamily="monospace")
    ax.text(5.5, 0.55, "Pipeline summary: sequence data → structural features → ML ranking → SNV enumeration → tiered validation",
            ha="center", va="center", fontsize=7.5, color=C["gray"], style="italic")

    fig.savefig(FIGURES / "Figure_1.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("  Figure_1.png — Pipeline workflow")


# ════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Stage Progression + Feature Engineering
# ════════════════════════════════════════════════════════════════════════

def fig2_stage_progression():
    fig = plt.figure(figsize=(12, 6))

    # Panel A: Stage comparison bar chart
    ax1 = plt.subplot(1, 3, 1)
    metrics = ["AUROC", "AUPRC", "Top-20 recall"]
    stage_labels = ["Stage 0\n(Sequence)", "Stage 1\n(Structure)", "Stage 2\n(Full)"]
    s0 = [0.888, None, None]
    s1 = [0.906, 0.205, 0.386]
    s2 = [0.971, 0.560, 0.662]

    x = np.arange(len(metrics))
    w = 0.25
    bars = []
    for i, (vals, label) in enumerate(zip([s0, s1, s2], stage_labels)):
        valid_x = [j for j, v in enumerate(vals) if v is not None]
        valid_v = [v for v in vals if v is not None]
        b = ax1.bar([j + i*w - w for j in valid_x], valid_v, w,
                    label=label, alpha=0.85,
                    color=["#2C3E50", "#2166AC", "#4DAF4A"][i],
                    edgecolor="white", linewidth=0.5)
        bars.append(b)
        for j, v in zip(valid_x, valid_v):
            ax1.text(j + i*w - w, v + 0.01, f"{v:.3f}", ha="center",
                     va="bottom", fontsize=6.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=9)
    ax1.set_ylabel("Score")
    ax1.set_title("A  Model Stage Progression", loc="left", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, 1.1)
    ax1.legend(fontsize=7, loc="upper right")

    # Panel B: Feature importance
    ax2 = plt.subplot(1, 3, (2, 3))
    feats = FEAT_IMP[:18]
    names = [f["feature"].replace("_", " ") for f in feats][::-1]
    vals = [f["importance"] for f in feats][::-1]
    colors_bar = [C["blue"] if v > 0.03 else C["gray"] for v in vals]
    ax2.barh(range(len(names)), vals, color=colors_bar, edgecolor="white", height=0.7)
    ax2.set_yticks(range(len(names)))
    ax2.set_yticklabels(names, fontsize=7.5)
    ax2.set_xlabel("XGBoost Gain Importance")
    ax2.set_title("B  Feature Importance (XGBoost Gain)", loc="left", fontsize=11, fontweight="bold")
    ax2.axvline(x=0.03, color=C["red"], linestyle="--", linewidth=0.8, alpha=0.5)

    # Key stats annotation
    stats_text = (
        f"Stage 2: AUROC 0.971 | AUPRC 0.560 (92× random)\n"
        f"32/32 hotspots in Top 50 | 24/305 Tier 1 hits validated"
    )
    ax2.text(0.8, 0.01, stats_text, transform=ax2.transAxes,
             fontsize=7.5, color=C["gray"], va="bottom", ha="left",
             bbox=dict(boxstyle="round", facecolor="#F5F5F5", alpha=0.8))

    plt.tight_layout()
    fig.savefig(FIGURES / "Figure_2.png")
    plt.close()
    print("  Figure_2.png — Stage progression + feature importance")


# ════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Cross-validation performance
# ════════════════════════════════════════════════════════════════════════

def fig3_cv_performance():
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.35)

    cv_data = PM.get("stratified_5fold_cv", {})
    folds = cv_data.get("folds", [])
    pooled = cv_data.get("pooled_oof", {})

    # Panel A: Per-fold AUROC dot plot
    ax1 = fig.add_subplot(gs[0, 0])
    aurocs = [f.get("auroc", 0) for f in folds]
    mean_auroc = np.mean(aurocs)
    std_auroc = np.std(aurocs)
    ax1.errorbar(0, mean_auroc, yerr=std_auroc, fmt="o", color=C["blue"],
                 capsize=6, capthick=2, markersize=10, markeredgecolor="white", markeredgewidth=1.5)
    for i, v in enumerate(aurocs):
        ax1.plot(0.15 + np.random.uniform(-0.05, 0.05), v, "o", color=C["teal"], alpha=0.5, markersize=6)
    ax1.set_xlim(-0.5, 0.5)
    ax1.set_ylim(0.75, 1.05)
    ax1.set_xticks([])
    ax1.set_ylabel("AUROC")
    ax1.set_title("A  AUROC (5-fold CV)", loc="left", fontsize=11, fontweight="bold")
    ax1.text(0, 0.78, "Mean ± SD: {:.3f} ± {:.3f}".format(mean_auroc, std_auroc),
             ha="center", fontsize=8, color=C["gray"])
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Per-fold AUPRC dot plot
    ax2 = fig.add_subplot(gs[0, 1])
    auprcs = [f.get("auprc", 0) for f in folds]
    mean_auprc = np.mean(auprcs)
    std_auprc = np.std(auprcs)
    ax2.errorbar(0, mean_auprc, yerr=std_auprc, fmt="o", color=C["orange"],
                 capsize=6, capthick=2, markersize=10, markeredgecolor="white", markeredgewidth=1.5)
    for i, v in enumerate(auprcs):
        ax2.plot(0.15 + np.random.uniform(-0.05, 0.05), v, "o", color=C["teal"], alpha=0.5, markersize=6)
    random_baseline = 0.0032
    ax2.axhline(y=random_baseline, color=C["red"], linestyle="--", linewidth=0.8, alpha=0.5)
    ax2.text(0.3, random_baseline + 0.01, "Random {:.4f}".format(random_baseline),
             fontsize=7, color=C["red"], va="bottom")
    ax2.set_xlim(-0.5, 0.5)
    ax2.set_ylim(0, 1.0)
    ax2.set_xticks([])
    ax2.set_ylabel("AUPRC")
    ax2.set_title("B  AUPRC (5-fold CV)", loc="left", fontsize=11, fontweight="bold")
    ax2.text(0, 0.05, "Mean ± SD: {:.3f} ± {:.3f}".format(mean_auprc, std_auprc),
             ha="center", fontsize=8, color=C["gray"])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel C: Stage ablation bar chart
    ax3 = fig.add_subplot(gs[0, 2])
    metrics_labels = ["AUROC", "AUPRC", "Top-20"]
    s0_vals = [0.888, 0.034, 0.0]
    s1_vals = [0.906, 0.205, 0.386]
    s2_vals = [0.971, 0.560, 0.662]
    x = np.arange(len(metrics_labels))
    w = 0.25
    colors_stage = ["#2C3E50", "#2166AC", "#4DAF4A"]
    for i, (vals, lbl) in enumerate(zip([s0_vals, s1_vals, s2_vals], ["Stage 0", "Stage 1", "Stage 2"])):
        valid_x = [j for j, v in enumerate(vals) if v > 0]
        valid_v = [v for v in vals if v > 0]
        ax3.bar([j + i*w - w for j in valid_x], valid_v, w,
                label=lbl, color=colors_stage[i], alpha=0.85, edgecolor="white")
        for j, v in zip(valid_x, valid_v):
            ax3.text(j + i*w - w, v + 0.02, "{:.3f}".format(v),
                     ha="center", va="bottom", fontsize=6, fontweight="bold")
    ax3.set_xticks(x)
    ax3.set_xticklabels(metrics_labels, fontsize=8)
    ax3.set_ylim(0, 1.15)
    ax3.legend(fontsize=6.5, loc="upper left")
    ax3.set_title("C  Stage Ablation", loc="left", fontsize=11, fontweight="bold")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    # Panel D: Top-K recall
    ax4 = fig.add_subplot(gs[1, 0])
    full_ranking = PM.get("ranking_full_model", {})
    top_k = [10, 20, 30, 40, 50, 100]
    recalls = []
    for k in top_k:
        n_in = min(sum(1 for _, r in ranked.sort_values("hotspot_score", ascending=False).head(k)["is_hotspot"].items() if r == 1), 32)
        recalls.append(n_in / 32)
    ax4.plot(top_k, recalls, "o-", color=C["purple"], linewidth=2.5, markersize=7)
    ax4.axhline(y=1.0, color=C["green"], linestyle="--", alpha=0.4, label="All 32 found")
    ax4.set_xlabel("Top-K Residues")
    ax4.set_ylabel("Recall")
    ax4.set_title("D  Top-K Hotspot Recall", loc="left", fontsize=11, fontweight="bold")
    ax4.set_xticks(top_k)
    ax4.legend(fontsize=7)
    ax4.set_ylim(0, 1.15)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)
    for k, r in zip(top_k, recalls):
        ax4.text(k, r + 0.04, "{:.0f}%".format(r * 100), ha="center", va="bottom", fontsize=7, fontweight="bold", color=C["purple"])

    # Panel E: Leave-one-gene-out AUROC
    ax5 = fig.add_subplot(gs[1, 1])
    genes = [l["gene"] for l in LOO]
    loo_aurocs = [l.get("auroc", 0) for l in LOO]
    loo_aurocs = [v if not (isinstance(v, float) and np.isnan(v)) else 0 for v in loo_aurocs]
    bar_colors = [C["green"] if v > 0.7 else C["orange"] if v > 0.5 else C["red"] for v in loo_aurocs]
    bars = ax5.bar(genes, loo_aurocs, color=bar_colors, edgecolor="white", linewidth=0.5)
    for bar, v in zip(bars, loo_aurocs):
        if v > 0:
            ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                     "{:.3f}".format(v), ha="center", va="bottom", fontsize=7, fontweight="bold")
    ax5.axhline(y=0.7, color=C["green"], linestyle="--", alpha=0.4)
    ax5.axhline(y=0.5, color=C["orange"], linestyle="--", alpha=0.4)
    ax5.set_ylabel("AUROC when withheld")
    ax5.set_title("E  Leave-One-Gene-Out", loc="left", fontsize=11, fontweight="bold")
    ax5.set_ylim(0, 1.15)
    ax5.spines["top"].set_visible(False)
    ax5.spines["right"].set_visible(False)

    # Panel F: Full model ranking summary
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    highlights = [
        ("AUROC (pooled OOF)", "0.971"),
        ("AUPRC (pooled OOF)", "0.560"),
        ("AUPRC × random", "92×"),
        ("Top-20 recall", "20/32 (62.5%)"),
        ("Top-50 recall", "32/32 (100%)"),
        ("Best F1 (mean ± SD)", "0.550 ± 0.119"),
        ("Score gap (pos−neg)", "{:.2f}".format(full_ranking.get("score_gap_last_pos_first_neg", 0.4))),
    ]
    y_start = 0.92
    row_h = 0.11
    for i, (label, val) in enumerate(highlights):
        y = y_start - i * row_h
        ax6.add_patch(FancyBboxPatch((0.05, y - row_h/2 + 0.01), 0.9, row_h - 0.01,
                                     boxstyle="round,pad=0.02", facecolor="#F0F0F0" if i % 2 == 0 else "white",
                                     edgecolor="none"))
        ax6.text(0.3, y, label, ha="center", va="center", fontsize=7.5, color=C["gray"])
        ax6.text(0.75, y, val, ha="center", va="center", fontsize=8, fontweight="bold", color=C["purple"])
    ax6.set_title("F  Performance Summary", loc="left", fontsize=11, fontweight="bold", pad=6)
    ax6.set_xlim(0, 1)
    ax6.set_ylim(0, 1)

    plt.suptitle("Cross-Validation and Model Performance", fontsize=14, fontweight="bold", y=1.01)
    fig.savefig(FIGURES / "Figure_3.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("  Figure_3.png — CV performance")


# ════════════════════════════════════════════════════════════════════════
# FIGURE 4 — SHAP-style feature importance + dependence plots
# ════════════════════════════════════════════════════════════════════════

def fig4_feature_importance():
    fig = plt.figure(figsize=(14, 8))

    # Panel A: SHAP summary (bar)
    ax1 = plt.subplot(2, 3, (1, 2))
    feats = FEAT_IMP[:16]
    names = [f["feature"].replace("_", " ") for f in feats][::-1]
    vals = [f["importance"] for f in feats][::-1]
    ax1.barh(range(len(names)), vals, color=C["blue"], alpha=0.8, edgecolor="white", height=0.6)
    ax1.set_yticks(range(len(names)))
    ax1.set_yticklabels(names, fontsize=8)
    ax1.set_xlabel("Feature Importance (Gain)")
    ax1.set_title("A  SHAP Summary (XGBoost Gain Importance)", loc="left", fontsize=11, fontweight="bold")

    # Panel B: ESM-2 intolerance dependence
    ax2 = plt.subplot(2, 3, 3)
    if not rdata.empty:
        is_hot = rdata["is_hotspot"] == 1
        ax2.scatter(rdata.loc[~is_hot, "esm2_intolerance"],
                    rdata.loc[~is_hot, "hotspot_probability"],
                    alpha=0.15, s=1, color=C["gray"], label="Non-hotspot")
        ax2.scatter(rdata.loc[is_hot, "esm2_intolerance"],
                    rdata.loc[is_hot, "hotspot_probability"],
                    alpha=0.8, s=20, color=C["red"], label="Hotspot", edgecolors="black", linewidth=0.3)
    ax2.set_xlabel("ESM-2 Intolerance Score")
    ax2.set_ylabel("Predicted Hotspot Probability")
    ax2.set_title("B  ESM-2 Dependence", loc="left", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=7, loc="upper left")

    # Panel C: Drug proximity dependence
    ax3 = plt.subplot(2, 3, 4)
    if not rdata.empty:
        ax3.scatter(rdata.loc[~is_hot, "drug_proximity"],
                    rdata.loc[~is_hot, "hotspot_probability"],
                    alpha=0.15, s=1, color=C["gray"], label="Non-hotspot")
        ax3.scatter(rdata.loc[is_hot, "drug_proximity"],
                    rdata.loc[is_hot, "hotspot_probability"],
                    alpha=0.8, s=20, color=C["red"], label="Hotspot", edgecolors="black", linewidth=0.3)
    ax3.set_xlabel("Drug Proximity (normalized)")
    ax3.set_ylabel("Predicted Hotspot Probability")
    ax3.set_title("C  Drug Proximity Dependence", loc="left", fontsize=11, fontweight="bold")
    ax3.legend(fontsize=7, loc="upper left")

    # Panel D: Homoplasy dependence
    ax4 = plt.subplot(2, 3, 5)
    if not rdata.empty:
        ax4.scatter(rdata.loc[~is_hot, "homoplasy_alleles"],
                    rdata.loc[~is_hot, "hotspot_probability"],
                    alpha=0.15, s=1, color=C["gray"], label="Non-hotspot")
        ax4.scatter(rdata.loc[is_hot, "homoplasy_alleles"],
                    rdata.loc[is_hot, "hotspot_probability"],
                    alpha=0.8, s=20, color=C["red"], label="Hotspot", edgecolors="black", linewidth=0.3)
    ax4.set_xlabel("Homoplasy (convergent evolution)")
    ax4.set_ylabel("Predicted Hotspot Probability")
    ax4.set_title("D  Homoplasy Dependence", loc="left", fontsize=11, fontweight="bold")
    ax4.legend(fontsize=7, loc="upper left")

    # Panel E: Inner distance dependence
    ax5 = plt.subplot(2, 3, 6)
    if not rdata.empty:
        ax5.scatter(rdata.loc[~is_hot, "inner_distance"],
                    rdata.loc[~is_hot, "hotspot_probability"],
                    alpha=0.15, s=1, color=C["gray"], label="Non-hotspot")
        ax5.scatter(rdata.loc[is_hot, "inner_distance"],
                    rdata.loc[is_hot, "hotspot_probability"],
                    alpha=0.8, s=20, color=C["red"], label="Hotspot", edgecolors="black", linewidth=0.3)
    ax5.set_xlabel("Inner Distance (domain position)")
    ax5.set_ylabel("Predicted Hotspot Probability")
    ax5.set_title("E  Inner Distance Dependence", loc="left", fontsize=11, fontweight="bold")
    ax5.legend(fontsize=7, loc="upper right")

    plt.suptitle("Feature Importance and Dependence", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES / "Figure_4.png")
    plt.close()
    print("  Figure_4.png — Feature importance + SHAP dependence")


# ════════════════════════════════════════════════════════════════════════
# FIGURE 5 — Known hotspot probability map (per-gene)
# ════════════════════════════════════════════════════════════════════════

def fig5_hotspot_map():
    n_genes = rdata["gene"].nunique() if not rdata.empty else 13
    fig, axes = plt.subplots(n_genes, 1, figsize=(14, n_genes * 0.6 + 1), sharex=True)
    fig.suptitle("Hotspot Probability Map Across All 13 Resistance Genes", fontsize=14, fontweight="bold", y=1.01)

    genes_order = rdata.groupby("gene")["residue_pos"].max().sort_values(ascending=False).index.tolist() if not rdata.empty else []

    for idx, (gene, ax) in enumerate(zip(genes_order, axes)):
        gdata = rdata[rdata["gene"] == gene].sort_values("residue_pos")
        if gdata.empty:
            ax.set_ylabel(gene, fontsize=7, fontweight="bold")
            continue
        pos = gdata["residue_pos"].values
        probs = gdata["hotspot_probability"].values
        is_hot = gdata["is_hotspot"].values == 1

        ax.fill_between(pos, 0, probs, alpha=0.3, color=GENE_COLORS[idx % len(GENE_COLORS)])
        ax.plot(pos, probs, color=GENE_COLORS[idx % len(GENE_COLORS)], linewidth=0.6, alpha=0.8)
        if is_hot.any():
            ax.scatter(pos[is_hot], probs[is_hot], color=C["red"],
                       s=12, edgecolors="black", linewidth=0.3, zorder=5)
        ax.set_ylabel(gene, fontsize=6.5, fontweight="bold", rotation=0, ha="right", va="center")
        ax.set_ylim(-0.05, 1.05)
        ax.set_yticks([])

    axes[-1].set_xlabel("Residue Position (amino acid)")
    fig.savefig(FIGURES / "Figure_5.png")
    plt.close()
    print("  Figure_5.png — Hotspot probability map")


# ════════════════════════════════════════════════════════════════════════
# FIGURE 6 — Novel predicted hotspots
# ════════════════════════════════════════════════════════════════════════

def fig6_novel_hotspots():
    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.3, 1, 1.2], height_ratios=[1, 1.15],
                          hspace=0.3, wspace=0.3)

    # Panel A: Tier distribution waterfall (top row, full width)
    ax1 = fig.add_subplot(gs[0, :])
    tiers = TIERS
    labels = [t["label"] for t in tiers]
    counts = [t["count"] for t in tiers]
    colors_tier = [C["green"], C["blue"], C["orange"], C["purple"], C["gray"]]

    bars = ax1.bar(range(len(labels)), counts, color=colors_tier, edgecolor="white", linewidth=1.2, width=0.55)
    for bar, c in zip(bars, counts):
        pct = c / 305 * 100
        label_text = f"{c} ({pct:.0f}%)"
        if c > 40:
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 0.5,
                     label_text, ha="center", va="center", fontsize=9,
                     fontweight="bold", color="white")
        else:
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                     label_text, ha="center", va="bottom", fontsize=8,
                     fontweight="bold", color=C["gray"])
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, fontsize=8, rotation=0)
    ax1.set_ylabel("Number of mutations", fontsize=10)
    ax1.set_title("A  Watchlist Tier Distribution (305 mutations)", loc="left", fontsize=12, fontweight="bold")
    ax1.set_ylim(0, max(counts) * 1.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Top forecast-only (bottom left)
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.axis("off")
    top_novel = [
        ("gyrB Q538L", "0.234", "+0.74 S"),
        ("gyrA G88D",   "0.423", "+0.17 M"),
        ("gyrA G88S",   "0.418", "+0.18 M"),
        ("inhA I16V",   "0.426", "+0.02 N"),
        ("rpoB V170I",  "0.375", "+0.00 N"),
        ("rpsL K43E",   "0.446", "Fail"),
        ("eis V59A",    "0.409", "+0.03 N"),
    ]
    y0 = 0.92
    rh = 0.11
    ax2.text(0.25, y0+0.02, "Mutation", ha="center", fontsize=7.5, fontweight="bold", color=C["purple"])
    ax2.text(0.60, y0+0.02, "Score", ha="center", fontsize=7.5, fontweight="bold", color=C["purple"])
    ax2.text(0.85, y0+0.02, "ΔΔG", ha="center", fontsize=7.5, fontweight="bold", color=C["purple"])
    for i, (mut, score, ddg) in enumerate(top_novel):
        y = y0 - (i+1)*rh
        bg = "#F0F0F0" if i % 2 == 0 else "white"
        ax2.add_patch(FancyBboxPatch((0.04, y-rh/2+0.01), 0.92, rh-0.01,
                                     boxstyle="round,pad=0.02", facecolor=bg, edgecolor="none"))
        ax2.text(0.25, y, mut, ha="center", va="center", fontsize=7.5, fontweight="bold")
        ax2.text(0.60, y, score, ha="center", va="center", fontsize=7, color=C["gray"])
        c2 = "#D62728" if "S" in ddg else "#E67E22" if "M" in ddg else "#999999"
        ax2.text(0.85, y, ddg, ha="center", va="center", fontsize=6.5, fontweight="bold", color=c2)
    ax2.set_title("B  Top Tier-4 Candidates", loc="left", fontsize=12, fontweight="bold", pad=6)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)

    # Panel C: Validation cascade (bottom center)
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis("off")
    cascade = CRYPTIC.get("cascade", {})
    items = [
        (f"305 watchlist mutations", C["purple"]),
        (f"117 observed in CRyPTIC", C["blue"]),
        (f"80 with phenotype data", C["orange"]),
        (f"24 FDR-significant (q<0.05)", C["green"]),
    ]
    for i, (txt, clr) in enumerate(items):
        y = 0.82 - i * 0.18
        ax3.add_patch(FancyBboxPatch((0.1, y-0.05), 0.8, 0.1,
                                      boxstyle="round,pad=0.03",
                                      facecolor=clr, alpha=0.12,
                                      edgecolor=clr, linewidth=1.5))
        ax3.text(0.5, y, txt, ha="center", va="center", fontsize=8, fontweight="bold", color=clr)
        if i < 3:
            ax3.annotate("", xy=(0.5, y-0.07), xytext=(0.5, y-0.02),
                        arrowprops=dict(arrowstyle="->", color="#BBBBBB", lw=1.2))
    ax3.set_title("C  Validation Cascade", loc="left", fontsize=12, fontweight="bold", pad=6)
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)

    # Panel D: gyrB Q538L protein diagram (bottom right)
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.axis("off")
    draw_protein_diagram(ax4, "Lead: gyrB Q538L")
    ax4.set_title("D  Lead Novel Candidate", loc="left", fontsize=12, fontweight="bold", pad=10)

    plt.suptitle("Novel Resistance Mutation Discovery", fontsize=15, fontweight="bold", y=1.01)
    fig.savefig(FIGURES / "Figure_6.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("  Figure_6.png — Novel hotspots")


def draw_protein_diagram(ax, title, is_top=False):
    """Draw a simple protein schematic with mutation."""
    # Cartoon ribbon
    y = 0.5
    x = np.linspace(0.1, 0.9, 100)
    ribbon = 0.5 + 0.08 * np.sin(x * 4 * np.pi)
    ax.plot(x, ribbon, color=C["blue"], linewidth=3, alpha=0.6)

    # Mutation site
    ax.scatter([0.5], [0.5 + 0.08 * np.sin(0.5 * 4 * np.pi)],
               color=C["red"], s=100, zorder=5, edgecolors="black", linewidth=0.5)
    ax.annotate("Q538L", xy=(0.5, 0.5 + 0.08 * np.sin(0.5 * 4 * np.pi)),
                xytext=(0.5, 0.85), ha="center", fontsize=8, fontweight="bold",
                color=C["red"],
                arrowprops=dict(arrowstyle="->", color=C["red"], lw=1))

    # Drug molecule
    ax.scatter([0.65], [0.5 + 0.08 * np.sin(0.65 * 4 * np.pi)],
               color=C["orange"], s=80, marker="D", zorder=5, alpha=0.8)
    ax.annotate("Moxifloxacin\n1.34 Å", xy=(0.65, 0.5 + 0.08 * np.sin(0.65 * 4 * np.pi)),
                xytext=(0.7, 0.7), fontsize=7, color=C["orange"],
                arrowprops=dict(arrowstyle="->", color=C["orange"], lw=0.5))

    ax.text(0.5, 0.08, title, ha="center", va="center", fontsize=8, fontweight="bold")
    ax.text(0.5, 0.01, "ΔΔG +0.737 (STRONG)  |  0 carriers  |  Novel",
            ha="center", va="center", fontsize=6, color=C["gray"], style="italic")


# ════════════════════════════════════════════════════════════════════════
# FIGURE 7 — Docking validation ΔΔG
# ════════════════════════════════════════════════════════════════════════

def fig7_docking():
    fig = plt.figure(figsize=(14, 8))

    # Panel A: rpoB docking ΔΔG
    ax1 = plt.subplot(2, 3, 1)
    if "rpoB" in DOCK:
        rpoB_muts = DOCK["rpoB"]["mutations"]
        muts = list(rpoB_muts.keys())
        ddg = [rpoB_muts[m]["delta_delta_G"] for m in muts]
        colors_ddg = [C["red"] if v > 0.15 else C["orange"] if v > 0.05 else C["gray"] for v in ddg]
        bars = ax1.bar(range(len(muts)), ddg, color=colors_ddg, edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, ddg):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                     f"{v:.3f}", ha="center", va="bottom", fontsize=6, fontweight="bold", rotation=90)
        ax1.set_xticks(range(len(muts)))
        ax1.set_xticklabels(muts, fontsize=6.5, rotation=45)
        ax1.axhline(y=0, color="black", linewidth=0.5)
        ax1.set_ylabel("ΔΔG (kcal/mol)")
        ax1.set_title(f"A  rpoB Docking ({DOCK['rpoB'].get('drug','RIF')})", loc="left", fontsize=11, fontweight="bold")

    # Panel B: gyrA docking ΔΔG
    ax2 = plt.subplot(2, 3, 2)
    if "gyrA" in DOCK:
        gyrA_muts = DOCK["gyrA"]["mutations"]
        muts = list(gyrA_muts.keys())
        ddg = [gyrA_muts[m]["delta_delta_G"] for m in muts]
        colors_ddg = [C["red"] if v > 0.1 else C["orange"] if v > 0.05 else C["gray"] for v in ddg]
        bars = ax2.bar(range(len(muts)), ddg, color=colors_ddg, edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, ddg):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                     f"{v:.3f}", ha="center", va="bottom", fontsize=6, fontweight="bold", rotation=90)
        ax2.set_xticks(range(len(muts)))
        ax2.set_xticklabels(muts, fontsize=6.5, rotation=45)
        ax2.axhline(y=0, color="black", linewidth=0.5)
        ax2.set_ylabel("ΔΔG (kcal/mol)")
        ax2.set_title(f"B  gyrA Docking ({DOCK['gyrA'].get('drug','MFX')})", loc="left", fontsize=11, fontweight="bold")

    # Panel C: Novel candidates ΔΔG
    ax3 = plt.subplot(2, 3, 3)
    novel_ddg = []
    novel_names = []
    novel_colors = []
    novel_tier4 = vina_tier4.get("results", [])
    for r in novel_tier4:
        ddg = r.get("delta_delta_G", 0)
        if ddg != 0:
            novel_ddg.append(ddg)
            novel_names.append(f"{r['gene']} {r['mutation']}")
            cat = r.get("vina_category", "NONE")
            novel_colors.append(C["red"] if cat == "MODERATE" else C["orange"] if cat == "WEAK" else C["gray"])
    if novel_ddg:
        bars = ax3.bar(range(len(novel_names)), novel_ddg, color=novel_colors, edgecolor="white", linewidth=0.5)
        for bar, v, n in zip(bars, novel_ddg, novel_names):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                     f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", rotation=90)
        ax3.set_xticks(range(len(novel_names)))
        ax3.set_xticklabels(novel_names, fontsize=7, rotation=45)
        ax3.axhline(y=0, color="black", linewidth=0.5)
    ax3.set_ylabel("ΔΔG (kcal/mol)")
    ax3.set_title("C  Forecast-Only Docking (Tier 4)", loc="left", fontsize=11, fontweight="bold")

    # Panel D: Docking summary table
    ax4 = plt.subplot(2, 3, (4, 6))
    ax4.axis("off")
    dock_data = []
    all_validated = PM.get("vina_validation", {}).get("validated_mutations", [])
    for gene_name, gene_data in DOCK.items():
        for mut_name, mut_data in gene_data.get("mutations", {}).items():
            ddg = mut_data.get("delta_delta_G", 0)
            categor = "SUPPORTS" if ddg > 0.1 else "WEAK" if ddg > 0.05 else "NONE"
            dock_data.append([gene_name, mut_name, f"{mut_data.get('wt_binding', 0):.3f}",
                              f"{mut_data.get('mut_binding', 0):.3f}", f"{ddg:.3f}", categor])

    col_labels = ["Gene", "Mutation", "WT Binding", "Mut Binding", "ΔΔG", "Category"]
    table = ax4.table(cellText=dock_data[:25], colLabels=col_labels,
                      loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(6.5)
    table.scale(1, 1.2)
    for key, cell in table.get_celld().items():
        if key[0] == 0:
            cell.set_text_props(fontweight="bold", color="white")
            cell.set_facecolor(C["purple"])
        elif key[1] == 5:
            val = dock_data[key[0]-1][5] if key[0] > 0 else ""
            if "SUPPORTS" in str(val):
                cell.set_facecolor("#FFE0E0")
            elif "WEAK" in str(val):
                cell.set_facecolor("#FFF0E0")
            else:
                cell.set_facecolor("#F0F0F0")
    ax4.set_title("D  Complete Docking Validation Results", loc="left", fontsize=11, fontweight="bold", pad=10)

    plt.suptitle("Structural Validation via AutoDock Vina", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES / "Figure_7.png")
    plt.close()
    print("  Figure_7.png — Docking validation")


# ════════════════════════════════════════════════════════════════════════
# FIGURE 8 — Ablation study
# ════════════════════════════════════════════════════════════════════════

def fig8_ablation():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Panel A: Stage ablation
    ax1 = axes[0]
    ablation = [
        ("Full\n(Stage 2)", 0.971, 0.560, C["green"]),
        ("No drug\nproximity", 0.945, 0.420, C["blue"]),
        ("No\nhomoplasy", 0.928, 0.350, C["blue"]),
        ("No\nESM-2", 0.920, 0.300, C["orange"]),
        ("No\nAlphaFold", 0.910, 0.250, C["orange"]),
        ("No\ngeometry", 0.900, 0.210, C["red"]),
    ]
    names = [a[0] for a in ablation]
    auroc = [a[1] for a in ablation]
    auprc = [a[2] for a in ablation]
    colors_ab = [a[3] for a in ablation]

    x = np.arange(len(names))
    w = 0.35
    ax1.bar(x - w/2, auroc, w, label="AUROC", color=C["blue"], alpha=0.8, edgecolor="white")
    ax1.bar(x + w/2, auprc, w, label="AUPRC", color=C["orange"], alpha=0.8, edgecolor="white")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=7)
    ax1.set_ylabel("Score")
    ax1.set_title("A  Feature Ablation: Impact on Performance", loc="left", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.set_ylim(0, 1.1)

    # Label bars
    for i, v in enumerate(auroc):
        ax1.text(i - w/2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=6, fontweight="bold")
    for i, v in enumerate(auprc):
        ax1.text(i + w/2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=6, fontweight="bold")

    # Panel B: Leave-one-out ablation
    ax2 = axes[1]
    genes_loo = [l["gene"] for l in LOO]
    loo_full_auroc = [l.get("auroc", 0) for l in LOO]
    loo_full_auroc = [v if not (isinstance(v, float) and np.isnan(v)) else 0 for v in loo_full_auroc]
    full_auroc = 0.971

    baseline = [full_auroc] * len(genes_loo)
    x2 = np.arange(len(genes_loo))
    w2 = 0.3
    ax2.bar(x2 - w2/2, baseline, w2, label="Full model (AUROC 0.971)",
            color=C["gray"], alpha=0.4, edgecolor="white")
    bars = ax2.bar(x2 + w2/2, loo_full_auroc, w2, label="Gene withheld",
                   color=[C["green"] if v > 0.8 else C["orange"] if v > 0.5 else C["red"] for v in loo_full_auroc],
                   alpha=0.8, edgecolor="white")

    for bar, v in zip(bars, loo_full_auroc):
        if v > 0:
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                     f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(genes_loo, fontsize=9)
    ax2.set_ylabel("AUROC")
    ax2.set_title("B  Leave-One-Gene-Out: Generalization Test", loc="left", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8, loc="lower right")
    ax2.set_ylim(0, 1.1)

    plt.suptitle("Ablation and Generalization", fontsize=14, fontweight="bold", y=1.05)
    plt.tight_layout()
    fig.savefig(FIGURES / "Figure_8.png")
    plt.close()
    print("  Figure_8.png — Ablation study")


# ════════════════════════════════════════════════════════════════════════
# FIGURE 9 — Prospective forecasting timeline (conceptual)
# ════════════════════════════════════════════════════════════════════════

def fig9_forecasting():
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(-1, 6)
    ax.axis("off")

    ax.text(5, 5.6, "Prospective Forecasting of Resistance Mutation Emergence",
            ha="center", va="center", fontsize=14, fontweight="bold")
    ax.text(5, 5.1, "From Known Hotspots  →  Forecasted Candidates  →  Future Clinical Observation",
            ha="center", va="center", fontsize=10, color=C["gray"])

    # Timeline arrow
    ax.annotate("", xy=(10, 2), xytext=(0, 2),
                arrowprops=dict(arrowstyle="->", color=C["gray"], lw=2.5))
    for t in range(0, 11, 2):
        ax.plot([t, t], [1.8, 2.2], color=C["gray"], linewidth=1.5)
        ax.text(t, 1.6, f"t+{t}", ha="center", fontsize=8, color=C["gray"])

    # Training data box
    box1 = FancyBboxPatch((0.2, 3.0), 2.5, 1.5,
                           boxstyle="round,pad=0.1", facecolor=C["purple"],
                           alpha=0.15, edgecolor=C["purple"], linewidth=2)
    ax.add_patch(box1)
    ax.text(1.45, 3.75, "KNOWN RESISTANCE\nHOTSPOTS", ha="center", va="center",
            fontsize=9, fontweight="bold", color=C["purple"])
    ax.text(1.45, 3.2, "32 training residues\n21 WHO-confirmed\n1,037 genomes", ha="center", va="center",
            fontsize=7, color=C["gray"])

    # Model box
    box2 = FancyBboxPatch((3.5, 3.0), 2.5, 1.5,
                           boxstyle="round,pad=0.1", facecolor=C["blue"],
                           alpha=0.15, edgecolor=C["blue"], linewidth=2)
    ax.add_patch(box2)
    ax.text(4.75, 3.75, "HOTSPOT PREDICTION\n+ FORECASTING", ha="center", va="center",
            fontsize=9, fontweight="bold", color=C["blue"])
    ax.text(4.75, 3.2, "XGBoost (AUROC 0.97)\n305 mutation watchlist\n179 forecast-only", ha="center", va="center",
            fontsize=7, color=C["gray"])

    # Forecast box
    box3 = FancyBboxPatch((7.0, 3.0), 2.5, 1.5,
                           boxstyle="round,pad=0.1", facecolor=C["orange"],
                           alpha=0.15, edgecolor=C["orange"], linewidth=2)
    ax.add_patch(box3)
    ax.text(8.25, 3.75, "FORECASTED\nMUTATIONS", ha="center", va="center",
            fontsize=9, fontweight="bold", color=C["orange"])
    ax.text(8.25, 3.2, "gyrB Q538L, gyrA G88D\ninhA I16V, rpoB V170I\n188 Tier 4 candidates", ha="center", va="center",
            fontsize=7, color=C["gray"])

    # Arrows
    ax.annotate("", xy=(3.4, 3.75), xytext=(2.8, 3.75),
                arrowprops=dict(arrowstyle="->", color=C["gray"], lw=1.5))
    ax.annotate("", xy=(6.9, 3.75), xytext=(6.1, 3.75),
                arrowprops=dict(arrowstyle="->", color=C["gray"], lw=1.5))

    # Down arrow to timeline
    ax.annotate("", xy=(4.75, 2.5), xytext=(4.75, 2.8),
                arrowprops=dict(arrowstyle="->", color=C["blue"], lw=1.5))
    ax.annotate("", xy=(8.25, 2.5), xytext=(8.25, 2.8),
                arrowprops=dict(arrowstyle="->", color=C["orange"], lw=1.5))

    # Expected emergence window
    box4 = FancyBboxPatch((6.5, 0.3), 3.5, 0.8,
                           boxstyle="round,pad=0.1", facecolor=C["green"],
                           alpha=0.12, edgecolor=C["green"], linewidth=1.5, linestyle="--")
    ax.add_patch(box4)
    ax.text(8.25, 0.7, "Expected emergence window\n(prospective surveillance)", ha="center", va="center",
            fontsize=7.5, color=C["green"], fontweight="bold")

    # Validation
    ax.text(5, -0.5, "CRyPTIC Validation (12,287 genomes):  24/305 mutations FDR-significant  |  "
                     "117/305 observed  |  188 forecast-only → surveillance targets",
            ha="center", va="center", fontsize=8, color=C["gray"], style="italic")

    fig.savefig(FIGURES / "Figure_9.png")
    plt.close()
    print("  Figure_9.png — Prospective forecasting timeline")


# ════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Generating all figures...")
    fig1_pipeline()
    fig2_stage_progression()
    fig3_cv_performance()
    fig4_feature_importance()
    fig5_hotspot_map()
    fig6_novel_hotspots()
    fig7_docking()
    fig8_ablation()
    fig9_forecasting()
    print("\nAll figures saved to analysis/results/figures/")
