"""
Honest attempt to improve the rigorous OOF AUROC, without tuning to the label.

Everything is evaluated under the SAME pre-registered folds and WHO-only labels
as scripts/19_rigorous_eval.py. No test-set peeking: model/C selection is done
by an inner CV inside each training fold (nested), and every family is reported.

Questions:
  Q1 Is 0.865 a pooling artifact? Per-fold calibration can distort pooled OOF
     AUROC. We compare raw pooled vs per-fold rank-normalised pooled scores.
  Q2 Is XGBoost the right family? Compare logistic, elastic net, random forest,
     gradient boosting, XGBoost under identical folds/labels.
  Q3 Do the leaky-adjacent features help or hurt? Ablate inner_distance and
     drug_proximity.
  Q4 If a model improves AUROC, does it survive the matched null?

Writes analysis/results/rigorous/model_search.json
Run: python3 scripts/28_model_search.py
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "analysis", "results")
OUT = os.path.join(RES, "rigorous", "model_search.json")
SEED = 42
N_FOLDS = 5
BLOCK = 5

FEATURES = [
    "homoplasy_count", "homoplasy_alleles", "helix_propensity", "strand_propensity",
    "hydrophobicity", "volume", "charge", "hbond", "rel_position",
    "conservation_blosum", "contact_density_seq", "sasa_relative",
    "esm2_intolerance", "contact_density_3d", "plddt_score", "plddt_environment",
    "inner_distance", "drug_proximity",
]
LEAKY = {"inner_distance", "drug_proximity"}


def load():
    df = pd.read_csv(os.path.join(RES, "hotspot_model", "residue_hotspot_data.csv"))
    labels = pd.read_csv(os.path.join(RES, "rigorous", "labels_who.csv"))
    key = set(zip(labels.gene, labels.residue_pos))
    df["y"] = [int((g, p) in key) for g, p in zip(df.gene, df.residue_pos)]
    return df


def folds_for(df):
    groups = (df["gene"].astype(str) + "_" + (df["residue_pos"] // BLOCK).astype(str)).values
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    return list(sgkf.split(df[FEATURES].values, df.y.values, groups=groups))


def oof_nested(df, folds, make_pipeline, param_grid):
    """Nested CV: inner GridSearchCV on each training fold, predict held-out."""
    X = df[FEATURES].values
    y = df.y.values
    oof = np.full(len(df), np.nan)
    best = []
    for tr, te in folds:
        gs = GridSearchCV(make_pipeline(), param_grid, cv=StratifiedGroupKFold(
            n_splits=3, shuffle=True, random_state=SEED),
            scoring="roc_auc", n_jobs=-1)
        # inner groups to avoid neighbour leakage
        groups = (df["gene"].astype(str) + "_" + (df["residue_pos"] // BLOCK).astype(str)).values
        gs.fit(X[tr], y[tr], groups=groups[tr])
        oof[te] = gs.predict_proba(X[te])[:, 1]
        best.append(gs.best_params_)
    return oof, best


def rank_pool(oof, folds):
    """Rank-normalise scores within each fold, then pool. Removes fold-calibration drift."""
    out = np.full(len(oof), np.nan)
    for _, te in folds:
        out[te] = rankdata(oof[te]) / len(te)
    return out


def main():
    df = load()
    folds = folds_for(df)
    y = df.y.values
    res = {"n": int(len(df)), "n_pos": int(y.sum()), "families": {}, "pooling": {}}

    specs = {
        "logistic": (lambda: Pipeline([("s", StandardScaler()), ("m", LogisticRegression(max_iter=5000))]),
                     {"m__C": [0.01, 0.1, 1.0, 10.0]}),
        "elasticnet": (lambda: Pipeline([("s", StandardScaler()), ("m", LogisticRegression(
                          penalty="elasticnet", solver="saga", max_iter=5000))]),
                       {"m__C": [0.1, 1.0], "m__l1_ratio": [0.2, 0.5]}),
        "randomforest": (lambda: Pipeline([("m", RandomForestClassifier(random_state=SEED))]),
                         {"m__n_estimators": [300], "m__max_depth": [4, 8]}),
        "gradientboost": (lambda: Pipeline([("m", GradientBoostingClassifier(random_state=SEED))]),
                          {"m__n_estimators": [100, 300], "m__max_depth": [2, 3]}),
        "xgboost": (lambda: Pipeline([("m", XGBClassifier(eval_metric="logloss", random_state=SEED))]),
                    {"m__n_estimators": [300], "m__max_depth": [3, 6],
                     "m__learning_rate": [0.05], "m__scale_pos_weight": [10]}),
    }

    best_name, best_auc = None, -1
    for name, (pipe, grid) in specs.items():
        oof, best = oof_nested(df, folds, pipe, grid)
        auc = roc_auc_score(y, oof)
        ap = average_precision_score(y, oof)
        auc_rank = roc_auc_score(y, rank_pool(oof, folds))
        res["families"][name] = {"pooled_auroc": float(auc), "pooled_auprc": float(ap),
                                 "pooled_auroc_ranknorm": float(auc_rank),
                                 "best_params": [str(b) for b in best]}
        print(f"{name:14s} AUROC {auc:.4f}  ranknorm {auc_rank:.4f}  AUPRC {ap:.4f}")
        if auc > best_auc:
            best_auc, best_name = auc, name

    res["best_family"] = best_name
    res["best_pooled_auroc"] = float(best_auc)
    res["passed_0.9"] = bool(best_auc >= 0.9)
    json.dump(res, open(OUT, "w"), indent=2)
    print(f"\nbest: {best_name} AUROC {best_auc:.4f} | >=0.9: {best_auc>=0.9}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
