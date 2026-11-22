"""
Frozen WHO third-edition temporal test.

Executes analysis/results/rigorous/temporal/FROZEN_ANALYSIS_PLAN.md exactly.
This script is written to RUN THE PLAN, not to choose one: it must not be
edited to add/remove models or change the metric after the catalogue is opened.

Usage:
    python3 scripts/26_who_third_edition_test.py --catalogue data/who/who_2026_mutations.csv

The catalogue is expected to be a CSV with at least the columns
    gene, mutation, pred
(as in data/who/who_2021_mutations.csv). It is hashed and the hash recorded
in the output BEFORE any scoring, so the exact input used is auditable.

Writes analysis/results/rigorous/temporal/temporal_third_edition_metrics.json
"""
import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, "analysis", "results")
FEAT = os.path.join(RES, "hotspot_model", "residue_hotspot_data.csv")
WHO21 = os.path.join(BASE, "data", "who", "who_2021_mutations.csv")
OUT = os.path.join(RES, "rigorous", "temporal", "temporal_third_edition_metrics.json")

SEED = 42
N_BOOT = 1000
N_PERM = 200
PLAN_SHA = "5eeab04d0765a2625756f041d013e83e55272cb02a5cae27aa8794277ff9ae5d"

# FROZEN §2: conservative feature set only.
FEATURES = [
    "homoplasy_count", "homoplasy_alleles", "helix_propensity", "strand_propensity",
    "hydrophobicity", "volume", "charge", "hbond", "rel_position",
    "conservation_blosum", "contact_density_seq", "sasa_relative",
    "esm2_intolerance", "contact_density_3d", "plddt_score", "plddt_environment",
]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def assert_plan_frozen():
    p = os.path.join(RES, "rigorous", "temporal", "FROZEN_ANALYSIS_PLAN.md")
    got = sha256_file(p)
    if got != PLAN_SHA:
        sys.exit(f"FROZEN PLAN CHANGED: {got} != {PLAN_SHA}. Amend the plan file's "
                 "Amendment log and update PLAN_SHA deliberately, or restore it.")


def load_r_residues(path, genes):
    df = pd.read_csv(path)
    if "pred" in df.columns:
        df = df[df["pred"].astype(str).str.upper() == "R"]
    out = set()
    for _, r in df.iterrows():
        g = str(r.get("gene", "")).strip()
        if g not in genes:
            continue
        m = re.match(r"^[A-Za-z*](\d+)", str(r.get("mutation", "")).replace("_", "", 1))
        if m:
            out.add((g, int(m.group(1))))
        elif pd.notna(r.get("residue_pos")):
            out.add((g, int(r["residue_pos"])))
    return out


def make_model():
    base = XGBClassifier(scale_pos_weight=10, max_depth=6, learning_rate=0.05,
                         n_estimators=300, subsample=0.8, colsample_bytree=0.8,
                         eval_metric="logloss", random_state=SEED)
    from sklearn.calibration import CalibratedClassifierCV
    return CalibratedClassifierCV(base, method="sigmoid", cv=5)


def fit_score(df, train_mask, y_train, feats, n_estimators=300, calibrate=True):
    X = df[feats].values
    scaler = StandardScaler().fit(X[train_mask])
    if calibrate:
        model = make_model()
    else:
        model = XGBClassifier(scale_pos_weight=10, max_depth=6, learning_rate=0.05,
                              n_estimators=n_estimators, subsample=0.8,
                              colsample_bytree=0.8, eval_metric="logloss",
                              random_state=SEED)
    model.fit(scaler.transform(X[train_mask]), y_train[train_mask])
    return model.predict_proba(scaler.transform(X))[:, 1]


def bootstrap(y, s, genes, n=N_BOOT, rng=None):
    rng = rng or np.random.default_rng(SEED)
    a, p = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        a.append(roc_auc_score(y[idx], s[idx]))
        p.append(average_precision_score(y[idx], s[idx]))
    return {"auroc_ci95": [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))],
            "auprc_ci95": [float(np.percentile(p, 2.5)), float(np.percentile(p, 97.5))]}


def strata_permute(y_train, df_train, rng):
    y = y_train.copy()
    dec = np.floor(df_train["homoplasy_alleles"].rank(pct=True).values * 10).astype(int)
    strata = {}
    for i, k in enumerate(zip(df_train["gene"].values, dec)):
        strata.setdefault(k, []).append(i)
    for idx in strata.values():
        if len(idx) < 2:
            continue
        idx = np.array(idx)
        y[idx] = rng.permutation(y[idx])
    return y


def nearest_known(df, train_pos, keys):
    tp = {k for k in train_pos}
    out = np.zeros(len(df))
    for i, (g, p) in enumerate(keys):
        same = [abs(p - q) for (gg, q) in tp if gg == g]
        glob = [abs(p - q) for (gg, q) in tp]
        out[i] = -(min(same) if same else (min(glob) if glob else 1e6))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalogue", required=True, help="WHO third-edition CSV")
    args = ap.parse_args()
    if not os.path.exists(args.catalogue):
        sys.exit(f"Catalogue not found: {args.catalogue}")
    assert_plan_frozen()

    df = pd.read_csv(FEAT).dropna(subset=FEATURES).reset_index(drop=True)
    genes = set(df["gene"].unique())
    keys = list(zip(df["gene"], df["residue_pos"].astype(int)))
    keyset = set(keys)

    res21 = load_r_residues(WHO21, genes)
    res3 = load_r_residues(args.catalogue, genes)
    test_res = res3 - res21
    train_pos = {k for k in res21 if k in keyset}
    test_pos = {k for k in test_res if k in keyset}

    in_test = np.array([k in test_pos for k in keys])
    in_train_pos = np.array([k in train_pos for k in keys])
    train_mask = ~in_test
    y_all = in_train_pos.astype(int)
    pool = ~in_train_pos
    y_pool = in_test[pool].astype(int)

    if y_pool.sum() == 0:
        sys.exit("No new R residues in the EFM panel for this catalogue; nothing to test.")

    out = {
        "protocol": "FROZEN_ANALYSIS_PLAN.md (SHA-256 " + PLAN_SHA + ")",
        "catalogue_path": args.catalogue,
        "catalogue_sha256": sha256_file(args.catalogue),
        "n_panel": int(len(df)),
        "n_train_pos_2021": int(len(train_pos)),
        "n_test_new_R": int(y_pool.sum()),
        "test_genes": {g: int(v) for g, v in
                       pd.Series([g for (g, _) in test_pos]).value_counts().items()},
    }

    # Models M1 + B1-B4 (FROZEN §3)
    scores = {"M1_efm": fit_score(df, train_mask, y_all, FEATURES, 300, True)}
    gene_rate = pd.Series(y_all[train_mask]).groupby(df.loc[train_mask, "gene"].values).mean()
    scores["B1_gene_prior"] = df["gene"].map(gene_rate).fillna(0).values
    scores["B2_nearest_known"] = nearest_known(df, train_pos, keys)
    scores["B3_homoplasy"] = df["homoplasy_alleles"].values
    gh = np.zeros(len(df))
    for g, idx in df.groupby("gene").groups.items():
        gh[df.index.get_indexer(idx)] = df.loc[idx, "homoplasy_alleles"].rank(pct=True).values
    scores["B4_gene_homoplasy"] = gh

    for name, s in scores.items():
        sp = s[pool]
        e = {"auroc": float(roc_auc_score(y_pool, sp)),
             "auprc": float(average_precision_score(y_pool, sp))}
        e.update(bootstrap(y_pool, sp, df.loc[pool, "gene"].values))
        order = np.argsort(-sp)
        rank = np.empty(len(sp), int); rank[order] = np.arange(1, len(sp) + 1)
        tr = rank[y_pool == 1]
        e["topk"] = {f"top_{k}": int((tr <= k).sum()) for k in (20, 50, 100)}
        e["median_rank"] = float(np.median(tr))
        out[name] = e

    # Matched null on M1 (FROZEN §4)
    rng = np.random.default_rng(SEED)
    tr_df = df.loc[train_mask].reset_index(drop=True)
    y_tr = y_all[train_mask]
    null = []
    for i in range(N_PERM):
        yp = y_all.copy()
        yp[train_mask] = strata_permute(y_tr, tr_df, rng)
        s = fit_score(df, train_mask, yp, FEATURES, 100, False)
        null.append(average_precision_score(y_pool, s[pool]))
    null = np.array(null)
    obs = out["M1_efm"]["auprc"]
    n_ex = int((null >= obs).sum())
    out["matched_null"] = {
        "null_mean": float(null.mean()), "null_std": float(null.std()),
        "null_max": float(null.max()), "n_exceeded": n_ex,
        "p_value": float((n_ex + 1) / (len(null) + 1)),
        "n_permutations": int(len(null)),
    }

    # Power gate (FROZEN §5.4)
    per_gene = out["test_genes"]
    out["power_gate"] = {
        "n_test": int(y_pool.sum()),
        "genes_with_5plus": int(sum(1 for v in per_gene.values() if v >= 5)),
        "passes": bool(sum(1 for v in per_gene.values() if v >= 5) >= 2),
    }

    # Pre-specified success criteria (FROZEN §5)
    rnd = float(y_pool.mean())
    best_base = max(out[b]["auprc"] for b in
                    ["B1_gene_prior", "B2_nearest_known", "B3_homoplasy", "B4_gene_homoplasy"])
    crit = {
        "1_ci_lower_gt_random": bool(out["M1_efm"]["auprc_ci95"][0] > rnd),
        "2_beats_all_baselines": bool(obs > best_base),
        "3_beats_matched_null": bool(out["matched_null"]["p_value"] < 0.05),
        "4_power_gate": out["power_gate"]["passes"],
    }
    crit["all_pass"] = all(crit.values())
    out["success_criteria"] = crit

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
