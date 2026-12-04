"""
Spent-test contamination check for the WHO third-edition temporal test.

The earlier WHO 2021 -> 2023-new test set was peeked at three times
(HONEST_REPORT.md). The third-edition test set is defined as residues newly R
in the third edition that were not R in 2021, which can still contain
residues that were already in the spent 2023 set. This script quantifies how
much of the third-edition result comes from those already-spent residues.

It recomputes the pre-registered M1 (conservative features, fixed
hyperparameters, Platt calibration) exactly as scripts/26_who_third_edition_test.py
does, then reports pooled AUPRC/AUROC on three test subsets:

  full       all 105 new-in-3rd-edition residues (the pre-registered number)
  clean      the 88 that were NOT in the spent 2023 test set
  spent      the 17 that were already seen

Reads only frozen files. Writes analysis/results/rigorous/temporal/
third_edition_spent_check.json
"""
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "analysis", "results")
TMP = os.path.join(RES, "rigorous", "temporal")
FEAT = os.path.join(RES, "hotspot_model", "residue_hotspot_data.csv")
WHO21 = os.path.join(BASE, "data", "who", "who_2021_mutations.csv")
WHO23 = os.path.join(BASE, "data", "who", "who_2023_mutations_from_garc.csv")
WHO3 = os.path.join(BASE, "data", "who", "who_third_edition.csv")
OUT = os.path.join(TMP, "third_edition_spent_check.json")
SEED = 42
FEATURES = [
    "homoplasy_count", "homoplasy_alleles",
    "helix_propensity", "strand_propensity", "hydrophobicity",
    "volume", "charge", "hbond", "rel_position",
    "conservation_blosum", "contact_density_seq",
    "sasa_relative", "esm2_intolerance", "contact_density_3d",
    "plddt_score", "plddt_environment",
]
AA_ROW = re.compile(r"^([A-Z])(\d+)([A-Z])(?::\d+)?$")


def load_r(path, genes):
    d = pd.read_csv(path)
    if "pred" in d.columns:
        d = d[d["pred"] == "R"]
    out = set()
    for _, r in d.iterrows():
        g = str(r["gene"])
        if g not in genes:
            continue
        if "residue_pos" in d.columns and pd.notna(r.get("residue_pos")):
            out.add((g, int(float(r["residue_pos"]))))
            continue
        m = AA_ROW.match(str(r.get("mutation", "")))
        if m:
            out.add((g, int(m.group(2))))
    return out


def fit_score(df, train_mask, y_train):
    X = df[FEATURES].values.astype(float)
    sc = StandardScaler().fit(X[train_mask])
    base = XGBClassifier(scale_pos_weight=10, max_depth=6, learning_rate=0.05,
                         n_estimators=300, subsample=0.8, colsample_bytree=0.8,
                         eval_metric="logloss", random_state=SEED)
    model = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    model.fit(sc.transform(X[train_mask]), y_train[train_mask])
    return model.predict_proba(sc.transform(X))[:, 1]


def boot(y, s, n=1000):
    rng = np.random.default_rng(SEED)
    a, p = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        a.append(roc_auc_score(y[idx], s[idx]))
        p.append(average_precision_score(y[idx], s[idx]))
    return {"auprc_ci95": [float(np.percentile(p, 2.5)), float(np.percentile(p, 97.5))],
            "auroc_ci95": [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]}


def subset(y_pool, s_pool, mask, name):
    yy, ss = y_pool[mask], s_pool[mask]
    if yy.sum() == 0 or yy.sum() == len(yy):
        return {"name": name, "n": int(len(yy)), "n_pos": int(yy.sum()),
                "auprc": None, "auroc": None}
    order = np.argsort(-ss)
    rank = np.empty(len(ss), dtype=int)
    rank[order] = np.arange(1, len(ss) + 1)
    pos_rank = rank[yy == 1]
    return {"name": name, "n": int(len(yy)), "n_pos": int(yy.sum()),
            "auprc": float(average_precision_score(yy, ss)),
            "auroc": float(roc_auc_score(yy, ss)), **boot(yy, ss),
            "top_20": int((pos_rank <= 20).sum()),
            "top_50": int((pos_rank <= 50).sum()),
            "top_100": int((pos_rank <= 100).sum()),
            "median_rank": float(np.median(pos_rank))}


def main():
    df = pd.read_csv(FEAT).dropna(subset=FEATURES).reset_index(drop=True)
    genes = set(df["gene"].unique())
    keys = list(zip(df["gene"], df["residue_pos"].astype(int)))
    keyset = set(keys)

    r21 = load_r(WHO21, genes)
    r23 = load_r(WHO23, genes)
    r3 = load_r(WHO3, genes)
    train_pos = {k for k in r21 if k in keyset}
    spent = {k for k in (r23 - r21) if k in keyset}
    test3 = {k for k in (r3 - r21) if k in keyset}
    overlap = test3 & spent

    in_test = np.array([k in test3 for k in keys])
    in_train_pos = np.array([k in train_pos for k in keys])
    train_mask = ~in_test
    y_all = in_train_pos.astype(int)
    pool = ~in_train_pos
    y_pool = in_test[pool].astype(int)
    is_spent = np.array([k in overlap for k in keys])[pool]

    s = fit_score(df, train_mask, y_all)
    sp = s[pool]
    out = {
        "n_test": int(y_pool.sum()),
        "n_spent": int(is_spent.sum()),
        "pct_spent": round(100 * is_spent.sum() / max(y_pool.sum(), 1), 1),
        "spent_by_gene": pd.Series([g for (g, _), m in zip(keys, is_spent)
                                   if m and (g, _) in overlap]).value_counts().to_dict(),
        "full": subset(y_pool, sp, np.ones(len(y_pool), bool), "full"),
        "clean": subset(y_pool, sp, ~is_spent, "clean"),
        "spent": subset(y_pool, sp, is_spent, "spent"),
        "note": ("clean = third-edition test positives that were never in the "
                 "spent 2023 set; it is the honest lower bound for this test."),
    }
    json.dump(out, open(OUT, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
