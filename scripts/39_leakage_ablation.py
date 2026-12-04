"""
Leakage ablation for the pocket-derived features.

Why: inner_distance and drug_proximity are built from per-gene pocket residue
lists (scripts/04d_docking_features.py, POCKET_RESIDUES) that were partly
assembled from known resistance positions (e.g. gyrA 90/91/94, rpsL 43/88,
embB 306/406/497, rpoB RRDR 426-452). 19/27 WHO-only positives therefore sit
inside their gene's pocket definition and get inner_distance = 0 by
construction. This is label-adjacent by construction, not a learning signal.

This script re-runs the pre-registered OOF evaluation (same folds, same labels,
same metric) under four feature sets, so the effect is measured rather than
argued:

  full             18 features (the pre-registered set)
  no_inner         drop inner_distance
  no_pocket        drop inner_distance + drug_proximity
  no_pocket_seq    also drop contact_density_seq, which counts curated
                   CORE_BINDING_RESIDUES within +/-50 (the same lists, coarser)
  homology_only    homoplasy + conservation + structure (no curated-list feature)

For each: pooled OOF AUROC/AUPRC with bootstrap CI, the pre-registered matched
null (gene x homoplasy decile), and the within-gene AUROC mean.

Writes analysis/results/rigorous/leakage_ablation.json
Run: python3 scripts/39_leakage_ablation.py
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "analysis", "results")
OUT = os.path.join(RES, "rigorous", "leakage_ablation.json")
SEED = 42
N_FOLDS = 5
BLOCK = 5
N_PERM = 200
N_BOOT = 1000

FULL = [
    "inner_distance", "homoplasy_count", "homoplasy_alleles",
    "helix_propensity", "strand_propensity", "hydrophobicity",
    "volume", "charge", "hbond", "rel_position",
    "conservation_blosum", "contact_density_seq",
    "sasa_relative", "esm2_intolerance", "contact_density_3d",
    "plddt_score", "plddt_environment", "drug_proximity",
]
SETS = {
    "full": FULL,
    "no_inner": [f for f in FULL if f != "inner_distance"],
    "no_pocket": [f for f in FULL if f not in ("inner_distance", "drug_proximity")],
    "no_pocket_seq": [f for f in FULL
                      if f not in ("inner_distance", "drug_proximity", "contact_density_seq")],
    "homology_only": ["homoplasy_count", "homoplasy_alleles", "conservation_blosum",
                      "esm2_intolerance"],
}


def load():
    df = pd.read_csv(os.path.join(RES, "hotspot_model", "residue_hotspot_data.csv"))
    labels = pd.read_csv(os.path.join(RES, "rigorous", "labels_who.csv"))
    key = set(zip(labels.gene, labels.residue_pos))
    df["y"] = [int((g, p) in key) for g, p in zip(df.gene, df.residue_pos)]
    df = df.dropna(subset=FULL).reset_index(drop=True)
    return df


def folds_for(df):
    groups = (df["gene"].astype(str) + "_" + (df["residue_pos"] // BLOCK).astype(str)).values
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    return list(sgkf.split(df[FULL].values, df.y.values, groups=groups))


def oof(df, feats, folds, y, calibrate=True):
    X = df[feats].values
    out = np.full(len(df), np.nan)
    for tr, te in folds:
        sc = StandardScaler().fit(X[tr])
        base = XGBClassifier(scale_pos_weight=10, max_depth=6, learning_rate=0.05,
                             n_estimators=300, subsample=0.8, colsample_bytree=0.8,
                             eval_metric="logloss", random_state=SEED)
        m = CalibratedClassifierCV(base, method="sigmoid", cv=5) if calibrate else base
        m.fit(sc.transform(X[tr]), y[tr])
        out[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
    return out


def boot(y, s, n=N_BOOT):
    rng = np.random.default_rng(SEED)
    a, p = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        a.append(roc_auc_score(y[idx], s[idx]))
        p.append(average_precision_score(y[idx], s[idx]))
    return {"auroc_ci95": [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))],
            "auprc_ci95": [float(np.percentile(p, 2.5)), float(np.percentile(p, 97.5))]}


def within_gene_auroc(df, s):
    vals = []
    for _, sub in df.assign(s=s).groupby("gene"):
        if sub.y.nunique() < 2:
            continue
        vals.append(roc_auc_score(sub.y, sub.s))
    return {"mean": float(np.mean(vals)), "min": float(np.min(vals)),
            "n_genes": int(len(vals))}


def matched_null(df, feats, folds, y, observed):
    rng = np.random.default_rng(SEED)
    dec = np.floor(df["homoplasy_alleles"].rank(pct=True).values * 10).astype(int)
    strata = {}
    for i, k in enumerate(zip(df["gene"].values, dec)):
        strata.setdefault(k, []).append(i)
    strata = {k: np.array(v) for k, v in strata.items() if len(v) > 1}
    null = []
    for _ in range(N_PERM):
        yp = y.copy()
        for idx in strata.values():
            yp[idx] = rng.permutation(yp[idx])
        s = oof(df, feats, folds, yp, calibrate=False)
        null.append(roc_auc_score(yp, s))
    null = np.array(null)
    n_ex = int((null >= observed).sum())
    return {"null_mean": float(null.mean()), "null_std": float(null.std()),
            "n_exceeded": n_ex, "n_permutations": N_PERM,
            "p_value": float((n_ex + 1) / (N_PERM + 1))}


def main():
    df = load()
    y = df.y.values
    folds = folds_for(df)
    res = {"n": int(len(df)), "n_pos": int(y.sum()), "sets": {}}
    for name, feats in SETS.items():
        s = oof(df, feats, folds, y)
        e = {"n_features": len(feats), "features": feats,
             "auroc": float(roc_auc_score(y, s)),
             "auprc": float(average_precision_score(y, s)),
             **boot(y, s),
             "within_gene_auroc": within_gene_auroc(df, s),
             "matched_null": matched_null(df, feats, folds, y, roc_auc_score(y, s))}
        res["sets"][name] = e
        print(f"{name:14s} AUROC {e['auroc']:.3f} [{e['auroc_ci95'][0]:.3f}-{e['auroc_ci95'][1]:.3f}]"
              f"  AUPRC {e['auprc']:.3f}  within-gene {e['within_gene_auroc']['mean']:.3f}"
              f"  matched-null p {e['matched_null']['p_value']:.4f}")
    json.dump(res, open(OUT, "w"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
