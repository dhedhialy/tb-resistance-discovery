"""
Signal decomposition: how much of resistance-site "forecasting" is explained
by which gene a residue is in, and how often the site recurs?

This addresses the matched-null failure directly. The pre-registered matched
null (gene x homoplasy decile) was not beaten, so we quantify *how much* of the
model's ranking is attributable to each component.

Components (all scored as ranking functions over the 6,350 residues):
  1. gene_prior      - P(positive | gene), the base rate per gene only
  2. homoplasy       - homoplasy_alleles only (site recurrence)
  3. gene+homoplasy  - rank within gene by homoplasy (the "matched" baseline)
  4. full_model      - the calibrated XGBoost hotspot probability
  5. residual        - full model's lift over gene+homoplasy

Also reports:
  - AUROC/AUPRC for each
  - a within-gene AUROC (how well the model ranks *inside* a gene)
  - a stratified bootstrap for the full-vs-(gene+homoplasy) AUROC difference
  - the observed matched-null p from rigorous_metrics.json is loaded for context

Writes analysis/results/rigorous/signal_decomposition.json
Run: python3 scripts/23_signal_decomposition.py
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "analysis", "results")
OUT = os.path.join(RES, "rigorous", "signal_decomposition.json")
SEED = 42


def load():
    res = pd.read_csv(os.path.join(RES, "hotspot_model", "residue_hotspot_data.csv"))
    labels = pd.read_csv(os.path.join(RES, "rigorous", "labels_who.csv"))
    # Label per the pre-registered protocol: WHO-only positives. Every residue
    # not in the label file is negative.
    key = set(zip(labels.gene, labels.residue_pos))
    res["y"] = [(g, p) in key for g, p in zip(res.gene, res.residue_pos)]
    res["y"] = res["y"].astype(int)
    return res


def gene_prior_scores(df):
    rate = df.groupby("gene").y.mean()
    return df.gene.map(rate).values


def gene_homoplasy_scores(df):
    """Rank within gene by homoplasy_alleles (the matched baseline)."""
    out = np.zeros(len(df))
    for g, idx in df.groupby("gene").groups.items():
        sub = df.loc[idx, "homoplasy_alleles"].rank(method="average", pct=True).values
        out[df.index.get_indexer(idx)] = sub
    return out


def metrics(y, s):
    if len(np.unique(y)) < 2:
        return {"auroc": None, "auprc": None}
    return {
        "auroc": float(roc_auc_score(y, s)),
        "auprc": float(average_precision_score(y, s)),
    }


def within_gene_auroc(df, score_col):
    """Mean per-gene AUROC over genes with >=2 classes; also min/max."""
    vals = {}
    for g, sub in df.groupby("gene"):
        if sub.y.nunique() < 2:
            continue
        vals[g] = float(roc_auc_score(sub.y, sub[score_col]))
    if not vals:
        return {}
    arr = np.array(list(vals.values()))
    return {
        "per_gene": {k: round(v, 4) for k, v in vals.items()},
        "mean": float(arr.mean()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "n_genes": int(len(arr)),
    }


def bootstrap_auroc_diff(df, col_a, col_b, n=2000, rng=None):
    """Paired, residue-stratified bootstrap for AUROC(a) - AUROC(b)."""
    rng = rng or np.random.default_rng(SEED)
    y = df.y.values
    a = df[col_a].values
    b = df[col_b].values
    diffs = []
    idx_all = np.arange(len(df))
    for _ in range(n):
        idx = rng.choice(idx_all, len(idx_all), replace=True)
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        diffs.append(roc_auc_score(yy, a[idx]) - roc_auc_score(yy, b[idx]))
    diffs = np.array(diffs)
    return {
        "mean": float(diffs.mean()),
        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "p_leq_0": float((diffs <= 0).mean()),
        "n": int(len(diffs)),
    }


def main():
    df = load()
    df["gene_prior"] = gene_prior_scores(df)
    df["gene_homoplasy"] = gene_homoplasy_scores(df)
    df["full_model"] = df["hotspot_probability"]
    df["homoplasy_only"] = df["homoplasy_alleles"]

    cols = ["gene_prior", "homoplasy_only", "gene_homoplasy", "full_model"]
    scores = {c: metrics(df.y.values, df[c].values) for c in cols}

    wg = {c: within_gene_auroc(df, c) for c in cols}

    diff_full_vs_matched = bootstrap_auroc_diff(df, "full_model", "gene_homoplasy")

    # Context: the pre-registered matched-null p
    rm = json.load(open(os.path.join(RES, "rigorous", "rigorous_metrics.json")))
    matched = rm["matched_null"]

    result = {
        "n_residues": int(len(df)),
        "n_positives": int(df.y.sum()),
        "n_positive_genes": int(df[df.y == 1].gene.nunique()),
        "pooled_metrics": {c: scores[c] for c in cols},
        "within_gene_auroc": wg,
        "full_minus_gene_homoplasy": diff_full_vs_matched,
        "pre_registered_matched_null": {
            "null_mean_auroc": round(matched["null_mean"], 4),
            "p_value": round(matched["p_value"], 4),
            "observed_auroc": round(rm["full_model"]["pooled_auroc"], 4),
            "observed_minus_null_mean": round(
                rm["full_model"]["pooled_auroc"] - matched["null_mean"], 4),
        },
        "interpretation": (
            "Compare full_model against gene_homoplasy. If the pooled AUROC "
            "difference has a CI that includes 0, the model adds no ranking "
            "skill beyond knowing the gene and the site's recurrence."
        ),
    }
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "within_gene_auroc"}, indent=2))
    print("within-gene AUROC means:",
          {c: round(wg[c].get("mean", float("nan")), 3) for c in cols})
    print("wrote", OUT)


if __name__ == "__main__":
    main()
