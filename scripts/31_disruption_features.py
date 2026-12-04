"""
Disruption features for loss-of-function resistance (e.g. the mmpR5 repressor).

Pocket distance is blind to LoF: a repressor is inactivated by destabilising or
truncating its protein, not by reshaping a drug pocket. This script aggregates
the per-substitution biophysics already enumerated in master_dataset.csv into
residue-level "disruption" features:

  worst BLOSUM62 (most damaging substitution at the residue)
  mean BLOSUM62
  frac of accessible substitutions that are stop-gain
  mean / max delta_dG_proxy
  max |charge change|, max |size change|, max |hydrophobicity change|
  frac loss_of_hbond

Then it asks the audit question: do these separate real positives from
background, and specifically do they lift mmpR5?

Evaluation is on the cross-validated benchmark (10 seeds), NOT the third-edition
catalogue, which has already been used once and must not be re-scored.

Writes analysis/results/rigorous/disruption_features.json and
      analysis/results/hotspot_model/disruption_table.csv
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "analysis", "results")
OUT = os.path.join(RES, "rigorous", "disruption_features.json")
TABLE = os.path.join(RES, "hotspot_model", "disruption_table.csv")
SEEDS = list(range(10))
BLOCK = 5

STRUCT = [
    "homoplasy_count", "homoplasy_alleles", "helix_propensity", "strand_propensity",
    "hydrophobicity", "volume", "charge", "hbond", "rel_position",
    "conservation_blosum", "contact_density_seq", "sasa_relative",
    "esm2_intolerance", "contact_density_3d", "plddt_score", "plddt_environment",
    "inner_distance", "drug_proximity",
]
DISC = ["disc_worst_blosum", "disc_mean_blosum", "disc_frac_stop",
        "disc_mean_ddg", "disc_max_ddg", "disc_max_abs_charge",
        "disc_max_abs_size", "disc_max_abs_hydro", "disc_frac_hbond_loss"]


def build_table():
    m = pd.read_csv(os.path.join(RES, "master_dataset.csv"), low_memory=False)
    g = m.groupby(["gene", "residue_pos"])
    t = pd.DataFrame({
        "disc_worst_blosum": g.blosum62.min(),
        "disc_mean_blosum": g.blosum62.mean(),
        "disc_frac_stop": g.is_stop.mean(),
        "disc_mean_ddg": g.delta_dG_proxy.mean(),
        "disc_max_ddg": g.delta_dG_proxy.max(),
        "disc_max_abs_charge": g.charge_change.apply(lambda s: s.abs().max()),
        "disc_max_abs_size": g.size_change.apply(lambda s: s.abs().max()),
        "disc_max_abs_hydro": g.delta_hydrophobicity.apply(lambda s: s.abs().max()),
        "disc_frac_hbond_loss": g.loss_of_hbond.mean(),
    }).reset_index()
    t.to_csv(TABLE, index=False)
    return t


def get_y(df):
    labels = pd.read_csv(os.path.join(RES, "rigorous", "labels_who.csv"))
    key = set(zip(labels.gene, labels.residue_pos))
    return np.array([int((g, p) in key) for g, p in zip(df.gene, df.residue_pos)])


def cv_auroc(df, feats, y, seed):
    X = df[feats].fillna(0).values
    groups = (df["gene"].astype(str) + "_" + (df["residue_pos"] // BLOCK).astype(str)).values
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups=groups))
    oof = np.full(len(df), np.nan)
    for tr, te in folds:
        m = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                          scale_pos_weight=10, subsample=0.8, colsample_bytree=0.8,
                          eval_metric="logloss", random_state=42)
        m.fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof), oof


def main():
    t = build_table()
    df = pd.read_csv(os.path.join(RES, "hotspot_model", "residue_hotspot_data.csv"))
    df = df.merge(t, on=["gene", "residue_pos"], how="left")
    y = get_y(df)

    # single-feature AUROC of each disruption feature
    single = {}
    for f in DISC:
        v = df[f].fillna(0).values
        if len(np.unique(v)) > 1:
            single[f] = float(roc_auc_score(y, v))

    # mmpR5 background: compare disruption of positives vs the rest of mmpR5
    mm = df[df.gene == "mmpR5"].copy()
    ymm = y[(df.gene == "mmpR5").values]
    mmp = {}
    for f in DISC + ["drug_proximity"]:
        pos = mm.loc[ymm == 1, f]
        neg = mm.loc[ymm == 0, f]
        mmp[f] = {"median_pos": float(pos.median()) if len(pos) else None,
                  "median_neg": float(neg.median()) if len(neg) else None}

    # Does adding disruption features improve the full model? 10 seeds.
    base_auc, comb_auc = [], []
    for s in SEEDS:
        a, _ = cv_auroc(df, STRUCT, y, s)
        b, _ = cv_auroc(df, STRUCT + DISC, y, s)
        base_auc.append(a)
        comb_auc.append(b)
    diff = np.array(comb_auc) - np.array(base_auc)

    out = {
        "single_feature_auroc": single,
        "mmpR5_pos_vs_bg_median": mmp,
        "structural_only": {"mean": float(np.mean(base_auc)), "std": float(np.std(base_auc))},
        "struct_plus_disruption": {"mean": float(np.mean(comb_auc)), "std": float(np.std(comb_auc))},
        "delta_mean": float(diff.mean()), "delta_std": float(diff.std()),
        "delta_per_seed": diff.tolist(),
        "n_pos": int(y.sum()), "n_mmpR5_pos": int(ymm.sum()),
    }
    json.dump(out, open(OUT, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
