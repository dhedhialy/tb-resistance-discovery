"""
Matched-null check for the improved OOF scores from scripts/28_model_search.py.

The pre-registered matched null (permute labels within (gene, homoplasy decile))
was not beaten by the original pipeline (p=0.0995). Here we apply the SAME null
to the nested-CV XGBoost scores, under both pooling schemes:

  raw        - pool per-fold probabilities directly
  ranknorm   - rank-normalise within fold, then pool (removes calibration drift)

If the improved AUROC is real, the observed score should exceed the null
distribution. If it is an artifact, the null will shift up with it.

Writes analysis/results/rigorous/model_search_matched_null.json
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "analysis", "results")
OUT = os.path.join(RES, "rigorous", "model_search_matched_null.json")
SEED = 42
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


def folds_for(df):
    groups = (df["gene"].astype(str) + "_" + (df["residue_pos"] // BLOCK).astype(str)).values
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    return list(sgkf.split(df[FEATURES].values, df.y.values, groups=groups))


def oof_fit(df, folds, y):
    X = df[FEATURES].values
    oof = np.full(len(df), np.nan)
    for tr, te in folds:
        m = Pipeline([("m", XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                                         scale_pos_weight=10, subsample=0.8,
                                         colsample_bytree=0.8, eval_metric="logloss",
                                         random_state=SEED))])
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
    folds = folds_for(df)
    y = df.y.values
    obs_raw = roc_auc_score(y, oof_fit(df, folds, y))
    obs_rn = roc_auc_score(y, rank_pool(oof_fit(df, folds, y), folds))

    rng = np.random.default_rng(SEED)
    null_raw, null_rn = [], []
    for i in range(N_PERM):
        yp = matched_permute(y, df, rng)
        o = oof_fit(df, folds, yp)
        # Score against the permuted labels the model was actually fit on;
        # scoring y (the real labels) would reward recovering the truth from
        # a shuffled fit, not measure the null.
        null_raw.append(roc_auc_score(yp, o))
        null_rn.append(roc_auc_score(yp, rank_pool(o, folds)))
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{N_PERM}")

    def summ(obs, null):
        null = np.array(null)
        n_ex = int((null >= obs).sum())
        return {"observed_auroc": float(obs), "null_mean": float(null.mean()),
                "null_std": float(null.std()), "null_max": float(null.max()),
                "n_exceeded": n_ex, "p_value": float((n_ex + 1) / (len(null) + 1))}

    res = {"raw": summ(obs_raw, null_raw), "ranknorm": summ(obs_rn, null_rn),
           "n_permutations": N_PERM}
    json.dump(res, open(OUT, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
