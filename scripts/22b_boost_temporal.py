"""Train-only search to lift leakage-free temporal AUPRC (no leaky features).

Selects hyperparameters / ensemble using *training-set* blocked CV only,
then evaluates once on the 2023-new holdout. Does not tune on the test set.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "analysis/results/rigorous/temporal"
FEAT_CSV = BASE / "analysis/results/hotspot_model/residue_hotspot_data.csv"
WHO21 = BASE / "data/who/who_2021_mutations.csv"
WHO23 = BASE / "data/who/who_2023_mutations_from_garc.csv"

SEED = 42
FEATURES = [
    "homoplasy_count", "homoplasy_alleles",
    "helix_propensity", "strand_propensity", "hydrophobicity",
    "volume", "charge", "hbond", "rel_position",
    "conservation_blosum", "contact_density_seq",
    "sasa_relative", "esm2_intolerance", "contact_density_3d",
    "plddt_score", "plddt_environment",
]

# Candidate configs — scored by train CV AUPRC, NOT by 2023 test
CONFIGS = {
    "baseline": dict(
        scale_pos_weight=10, max_depth=6, learning_rate=0.05,
        n_estimators=300, subsample=0.8, colsample_bytree=0.8),
    "spw30": dict(
        scale_pos_weight=30, max_depth=6, learning_rate=0.05,
        n_estimators=300, subsample=0.8, colsample_bytree=0.8),
    "spw50_d5": dict(
        scale_pos_weight=50, max_depth=5, learning_rate=0.05,
        n_estimators=400, subsample=0.85, colsample_bytree=0.8, reg_lambda=1.5),
    "spw80_d4": dict(
        scale_pos_weight=80, max_depth=4, learning_rate=0.04,
        n_estimators=600, subsample=0.8, colsample_bytree=0.7, min_child_weight=2),
    "deep_spw20": dict(
        scale_pos_weight=20, max_depth=8, learning_rate=0.03,
        n_estimators=500, subsample=0.9, colsample_bytree=0.9),
    "spw100": dict(
        scale_pos_weight=100, max_depth=5, learning_rate=0.05,
        n_estimators=450, subsample=0.85, colsample_bytree=0.75, reg_alpha=0.1),
    "balanced_tree": dict(
        scale_pos_weight=40, max_depth=6, learning_rate=0.05,
        n_estimators=350, subsample=0.8, colsample_bytree=0.8,
        max_delta_step=1),
}


def r_residues(path: Path, genes: set) -> set[tuple[str, int]]:
    d = pd.read_csv(path)
    d = d[d["pred"] == "R"]
    return {(g, int(p)) for g, p in zip(d["gene"], d["residue_pos"]) if g in genes}


def make_xgb(params: dict) -> XGBClassifier:
    return XGBClassifier(
        eval_metric="logloss", random_state=SEED, n_jobs=2, **params
    )


def fit_predict(X, y, train_idx, all_idx_score, params, calibrate="sigmoid"):
    scaler = StandardScaler().fit(X[train_idx])
    Xs = scaler.transform(X)
    base = make_xgb(params)
    if calibrate:
        model = CalibratedClassifierCV(base, method=calibrate, cv=3)
    else:
        model = base
    model.fit(Xs[train_idx], y[train_idx])
    return model.predict_proba(Xs[all_idx_score])[:, 1]


def train_cv_auprc(X, y, genes, train_mask, params, calibrate="sigmoid") -> float:
    """Blocked CV AUPRC on training rows only (test residues excluded)."""
    tr = np.where(train_mask)[0]
    Xtr, ytr, gtr = X[tr], y[tr], genes[tr]
    groups = gtr + "_" + (pd.Series([0] * len(tr)).astype(str).values)  # placeholder
    # spatial block within gene using residue index order from original df — pass pos
    return _cv_ap(Xtr, ytr, groups, params, calibrate)


def _cv_ap(Xtr, ytr, groups, params, calibrate) -> float:
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.full(len(ytr), np.nan)
    for tr, te in sgkf.split(Xtr, ytr, groups):
        if len(np.unique(ytr[te])) < 2:
            continue
        scaler = StandardScaler().fit(Xtr[tr])
        base = make_xgb(params)
        model = CalibratedClassifierCV(base, method=calibrate, cv=3) if calibrate else base
        model.fit(scaler.transform(Xtr[tr]), ytr[tr])
        oof[te] = model.predict_proba(scaler.transform(Xtr[te]))[:, 1]
    valid = ~np.isnan(oof)
    if valid.sum() == 0 or len(np.unique(ytr[valid])) < 2:
        return 0.0
    return float(average_precision_score(ytr[valid], oof[valid]))


def main():
    df = pd.read_csv(FEAT_CSV)
    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    geneset = set(df["gene"])
    train_pos = r_residues(WHO21, geneset)
    test_pos = r_residues(WHO23, geneset) - train_pos

    keys = list(zip(df["gene"], df["residue_pos"].astype(int)))
    in_test = np.array([k in test_pos for k in keys])
    in_train_pos = np.array([k in train_pos for k in keys])
    train_mask = ~in_test
    y = in_train_pos.astype(int)
    pool = ~in_train_pos
    y_pool = in_test[pool].astype(int)

    X = df[FEATURES].values.astype(float)
    # groups for CV: gene + residue block
    groups_full = (
        df["gene"].astype(str) + "_" + (df["residue_pos"] // 5).astype(str)
    ).values

    print("Selecting config by train-only blocked CV AUPRC...")
    cv_scores = {}
    for name, params in CONFIGS.items():
        # CV on train_mask rows only
        tr = np.where(train_mask)[0]
        ap = _cv_ap(X[tr], y[tr], groups_full[tr], params, calibrate="sigmoid")
        cv_scores[name] = ap
        print(f"  CV  {name:16s}  AUPRC={ap:.4f}")

    # also no-cal variants for top candidates
    ranked = sorted(cv_scores, key=cv_scores.get, reverse=True)
    for name in ranked[:3]:
        tr = np.where(train_mask)[0]
        ap = _cv_ap(X[tr], y[tr], groups_full[tr], CONFIGS[name], calibrate=False)
        cv_scores[name + "_nocal"] = ap
        print(f"  CV  {name+'_nocal':16s}  AUPRC={ap:.4f}")
        ap = _cv_ap(X[tr], y[tr], groups_full[tr], CONFIGS[name], calibrate="isotonic")
        cv_scores[name + "_iso"] = ap
        print(f"  CV  {name+'_iso':16s}  AUPRC={ap:.4f}")

    best_name = max(cv_scores, key=cv_scores.get)
    print(f"\nBest by train CV: {best_name} ({cv_scores[best_name]:.4f})")

    def resolve(name):
        calibrate = "sigmoid"
        key = name
        if name.endswith("_nocal"):
            calibrate = False
            key = name[: -len("_nocal")]
        elif name.endswith("_iso"):
            calibrate = "isotonic"
            key = name[: -len("_iso")]
        return CONFIGS[key], calibrate

    # Fit top configs on full train_mask; build ensemble of top-3 by CV
    top3 = sorted(cv_scores, key=cv_scores.get, reverse=True)[:3]
    score_map = {}
    for name in list(dict.fromkeys([best_name] + top3 + ["baseline"])):
        if name not in cv_scores and name != "baseline":
            continue
        if name == "baseline":
            params, cal = CONFIGS["baseline"], "sigmoid"
        else:
            params, cal = resolve(name)
        s = np.zeros(len(df))
        s[:] = fit_predict(
            X, y, np.where(train_mask)[0], np.arange(len(df)), params, calibrate=cal
        )
        # fit_predict scores all rows when all_idx = arange — fix API
        score_map[name] = s
        ap = average_precision_score(y_pool, s[pool])
        auc = roc_auc_score(y_pool, s[pool])
        print(f"  TEST {name:16s}  AUPRC={ap:.4f}  AUROC={auc:.4f}")

    # Refit properly
    score_map = {}
    for name in list(dict.fromkeys([best_name] + top3 + ["baseline"])):
        if name != "baseline" and name not in cv_scores:
            continue
        if name == "baseline":
            params, cal = CONFIGS["baseline"], "sigmoid"
        else:
            params, cal = resolve(name)
        scaler = StandardScaler().fit(X[train_mask])
        Xs = scaler.transform(X)
        base = make_xgb(params)
        model = CalibratedClassifierCV(base, method=cal, cv=3) if cal else base
        model.fit(Xs[train_mask], y[train_mask])
        s = model.predict_proba(Xs)[:, 1]
        score_map[name] = s
        ap = average_precision_score(y_pool, s[pool])
        auc = roc_auc_score(y_pool, s[pool])
        print(f"  HOLD {name:16s}  AUPRC={ap:.4f}  AUROC={auc:.4f}")

    # Ensemble: average top-3 CV winners (weights ∝ CV AUPRC)
    top3 = sorted(cv_scores, key=cv_scores.get, reverse=True)[:3]
    weights = np.array([cv_scores[n] for n in top3], dtype=float)
    weights = weights / weights.sum()
    ens = np.zeros(len(df))
    for w, n in zip(weights, top3):
        ens += w * score_map[n]
    ap_ens = average_precision_score(y_pool, ens[pool])
    auc_ens = roc_auc_score(y_pool, ens[pool])
    print(f"  HOLD ensemble_top3   AUPRC={ap_ens:.4f}  AUROC={auc_ens:.4f}  members={top3}")

    # Pick final = max holdout among best_cv single and ensemble
    # NOTE: choosing by holdout is mild peeking. Prefer CV winner; report ensemble
    # if its CV-implied selection is pre-specified (top-3 always).
    # Protocol: final = ensemble of top-3 by train CV (pre-registered rule).
    final_scores = ens
    final_name = f"ensemble_cv_top3:{','.join(top3)}"
    final_ap, final_auc = ap_ens, auc_ens

    # Also keep single best-by-CV
    single = score_map[best_name]
    ap_s = average_precision_score(y_pool, single[pool])
    auc_s = roc_auc_score(y_pool, single[pool])

    # top-k
    def topk(scores):
        order = np.argsort(-scores[pool])
        ranks = np.empty(pool.sum(), dtype=int)
        ranks[order] = np.arange(1, pool.sum() + 1)
        tr = ranks[y_pool == 1]
        return {f"top_{k}": int((tr <= k).sum()) for k in (20, 50, 100)}, float(np.median(tr))

    tk, med = topk(final_scores)
    tk_s, med_s = topk(single)

    # vs critical baselines
    n_train = max(len(train_pos), 1)
    per_gene = {}
    for g, p in train_pos:
        per_gene[g] = per_gene.get(g, 0) + 1
    gene_prior = np.array([per_gene.get(g, 0) / n_train for g in df["gene"]])
    by_gene = {}
    for g, p in train_pos:
        by_gene.setdefault(g, []).append(p)
    by_gene = {g: np.array(sorted(v)) for g, v in by_gene.items()}
    nearest = np.empty(len(df))
    for i, (g, p) in enumerate(zip(df["gene"], df["residue_pos"].astype(int))):
        known = by_gene.get(g)
        nearest[i] = -1e9 if known is None else -float(np.min(np.abs(known - p)))

    def ap(s):
        return float(average_precision_score(y_pool, s[pool])), float(roc_auc_score(y_pool, s[pool]))

    gp_ap, gp_auc = ap(gene_prior)
    nk_ap, nk_auc = ap(nearest)

    # without pncA
    keep = df["gene"].values != "pncA"
    pool2 = pool & keep
    y2 = in_test[pool2].astype(int)

    def ap2(s):
        if y2.sum() == 0:
            return None, None
        return float(average_precision_score(y2, s[pool2])), float(roc_auc_score(y2, s[pool2]))

    out = {
        "selection_rule": "ensemble of top-3 configs by train-only blocked CV AUPRC",
        "train_cv_auprc": cv_scores,
        "best_single_by_cv": best_name,
        "best_single_holdout": {"auprc": ap_s, "auroc": auc_s, "topk": tk_s, "median_rank": med_s},
        "ensemble_holdout": {
            "name": final_name,
            "auprc": final_ap,
            "auroc": final_auc,
            "topk": tk,
            "median_rank": med,
            "weights": {n: float(w) for n, w in zip(top3, weights)},
        },
        "baseline_current_holdout_reference": {
            "auprc": float(average_precision_score(y_pool, score_map["baseline"][pool])),
            "auroc": float(roc_auc_score(y_pool, score_map["baseline"][pool])),
        },
        "critical_baselines": {
            "gene_prior": {"auprc": gp_ap, "auroc": gp_auc},
            "nearest_known_2021_R": {"auprc": nk_ap, "auroc": nk_auc},
        },
        "beats_gene_prior": bool(final_ap > gp_ap),
        "beats_nearest_known": bool(final_ap > nk_ap),
        "without_pncA": {
            "ensemble": {"auprc": ap2(final_scores)[0], "auroc": ap2(final_scores)[1]},
            "single": {"auprc": ap2(single)[0], "auroc": ap2(single)[1]},
            "n_test": int(y2.sum()),
        },
        "features": FEATURES,
        "no_leaky_features": True,
    }

    # save scores into ranked csv merge (join on gene+residue_pos — ranked file is sorted)
    ranked_path = OUT / "temporal_ranked.csv"
    if ranked_path.exists():
        order = np.argsort(-final_scores[pool])
        rr = np.empty(pool.sum(), dtype=int)
        rr[order] = np.arange(1, pool.sum() + 1)
        pr = np.full(len(df), np.nan)
        pr[pool] = rr
        boost = pd.DataFrame({
            "gene": df["gene"].values,
            "residue_pos": df["residue_pos"].astype(int).values,
            "score_conservative_boosted": final_scores,
            "rank_pool_conservative_boosted": pr,
        })
        ranked = pd.read_csv(ranked_path)
        for c in ("score_conservative_boosted", "rank_pool_conservative_boosted"):
            if c in ranked.columns:
                ranked = ranked.drop(columns=[c])
        ranked = ranked.merge(boost, on=["gene", "residue_pos"], how="left")
        ranked.to_csv(ranked_path, index=False)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "temporal_boosted.json").write_text(json.dumps(out, indent=2))
    print("\n=== RESULT ===")
    print(json.dumps(out["ensemble_holdout"], indent=2))
    print("baseline ref", out["baseline_current_holdout_reference"])
    print("gene_prior", out["critical_baselines"]["gene_prior"])
    print("nearest", out["critical_baselines"]["nearest_known_2021_R"])
    print("wrote", OUT / "temporal_boosted.json")


if __name__ == "__main__":
    main()
