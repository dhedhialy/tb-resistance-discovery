"""
Seed-replication of the #5 model-search result.

The uncalibrated depth-3 XGBoost pooled OOF AUROC (0.975) was chosen after
seeing results, so it cannot be "pre-registered" now. The honest test is
replication: does it hold across independent fold seeds?

For each seed in SEEDS we rebuild the (gene, pos//5) StratifiedGroupKFold split,
fit the SAME fixed configuration (no per-seed model selection), and record
pooled AUROC, rank-normalised AUROC, and AUPRC. We also run the matched null
for a subset of seeds.

If the mean is stable and the per-seed spread is small, the result is robust.
If it swings, it was a lucky split and must be reported as such.

Writes analysis/results/rigorous/model_search_replication.json
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "analysis", "results")
OUT = os.path.join(RES, "rigorous", "model_search_replication.json")
SEEDS = list(range(10))
NULL_SEEDS = [0, 1, 2]
N_PERM = 200
BLOCK = 5
FEATURES = [
    "homoplasy_count", "homoplasy_alleles", "helix_propensity", "strand_propensity",
    "hydrophobicity", "volume", "charge", "hbond", "rel_position",
    "conservation_blosum", "contact_density_seq", "sasa_relative",
    "esm2_intolerance", "contact_density_3d", "plddt_score", "plddt_environment",
    "inner_distance", "drug_proximity",
]


def load():
    df = pd.read_csv(os.path.join(RES, "hotspot_model", "residue_hotspot_data.csv"))
    labels = pd.read_csv(os.path.join(RES, "rigorous", "labels_who.csv"))
    key = set(zip(labels.gene, labels.residue_pos))
    df["y"] = [int((g, p) in key) for g, p in zip(df.gene, df.residue_pos)]
    return df


def folds_for(df, seed):
    groups = (df["gene"].astype(str) + "_" + (df["residue_pos"] // BLOCK).astype(str)).values
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    return list(sgkf.split(df[FEATURES].values, df.y.values, groups=groups))


def oof_fit(df, folds, y):
    X = df[FEATURES].values
    oof = np.full(len(df), np.nan)
    for tr, te in folds:
        m = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                          scale_pos_weight=10, subsample=0.8, colsample_bytree=0.8,
                          eval_metric="logloss", random_state=42)
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return oof


def rank_pool(oof, folds):
    out = np.full(len(oof), np.nan)
    for _, te in folds:
        out[te] = rankdata(oof[te]) / len(te)
    return out


def matched_permute(y, df, rng):
    yy = y.copy()
    dec = np.floor(df["homoplasy_alleles"].rank(pct=True).values * 10).astype(int)
    strata = {}
    for i, k in enumerate(zip(df["gene"].values, dec)):
        strata.setdefault(k, []).append(i)
    for idx in strata.values():
        if len(idx) < 2:
            continue
        idx = np.array(idx)
        yy[idx] = rng.permutation(yy[idx])
    return yy


def main():
    df = load()
    y = df.y.values
    rows = []
    for seed in SEEDS:
        folds = folds_for(df, seed)
        oof = oof_fit(df, folds, y)
        rows.append({"seed": seed,
                     "auroc": float(roc_auc_score(y, oof)),
                     "auroc_ranknorm": float(roc_auc_score(y, rank_pool(oof, folds))),
                     "auprc": float(average_precision_score(y, oof))})
        print(f"seed {seed}: AUROC {rows[-1]['auroc']:.4f}  ranknorm {rows[-1]['auroc_ranknorm']:.4f}")
    aucs = np.array([r["auroc"] for r in rows])
    out = {"seeds": rows,
           "auroc_mean": float(aucs.mean()), "auroc_std": float(aucs.std()),
           "auroc_min": float(aucs.min()), "auroc_max": float(aucs.max()),
           "n_seeds": len(SEEDS), "nulls": {}}

    for seed in NULL_SEEDS:
        rng = np.random.default_rng(seed)
        folds = folds_for(df, seed)
        obs = roc_auc_score(y, oof_fit(df, folds, y))
        null = []
        for _ in range(N_PERM):
            yp = matched_permute(y, df, rng)
            o = oof_fit(df, folds, yp)
            # score against the permuted labels the model was fit on, not y
            null.append(roc_auc_score(yp, o))
        null = np.array(null)
        n_ex = int((null >= obs).sum())
        out["nulls"][str(seed)] = {"observed": float(obs), "null_mean": float(null.mean()),
                                  "null_max": float(null.max()),
                                  "p_value": float((n_ex + 1) / (N_PERM + 1))}
        print(f"seed {seed} matched null: obs {obs:.4f} null {null.mean():.4f} p {out['nulls'][str(seed)]['p_value']:.4f}")

    json.dump(out, open(OUT, "w"), indent=2)
    print(f"\nAUROC across {len(SEEDS)} seeds: {aucs.mean():.4f} +/- {aucs.std():.4f} "
          f"[{aucs.min():.4f}, {aucs.max():.4f}]")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
