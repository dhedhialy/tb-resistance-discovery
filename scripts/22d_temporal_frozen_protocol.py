"""Frozen temporal protocol (Davidson correction).

Development uses ONLY WHO-2021 labels (blocked CV / leave-one-gene).
2023-new residues are evaluated ONCE at the end for the CV-winning config.

Also runs a score-fixed within-gene shuffle null (default 10_000) on the
first-look conservative ranking scores — tests whether pncA top-ranking of
the 15 later-confirmed sites beats chance inside pncA.

Does NOT promote 0.670 / 0.824. Primary narrative remains first-look 0.507;
this script exists to (a) document honest process, (b) produce a CV-frozen
config for any *future* fresh test set (e.g. WHO 3rd edition).

Outputs: analysis/results/rigorous/temporal/temporal_frozen_protocol.json
"""
from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "analysis/results/rigorous/temporal"
FEAT = BASE / "analysis/results/hotspot_model/residue_hotspot_data.csv"
WHO21 = BASE / "data/who/who_2021_mutations.csv"
WHO23 = BASE / "data/who/who_2023_mutations_from_garc.csv"

SEED = 42
N_WITHIN_GENE = 10_000

# First-look / primary feature set (leakage-free). No LOO-dist, no gene_prior,
# no drug features — matches the 0.507 run.
FEATURES = [
    "homoplasy_count", "homoplasy_alleles",
    "helix_propensity", "strand_propensity", "hydrophobicity",
    "volume", "charge", "hbond", "rel_position",
    "conservation_blosum", "contact_density_seq",
    "sasa_relative", "esm2_intolerance", "contact_density_3d",
    "plddt_score", "plddt_environment",
]

# Small grid scored ONLY on 2021 blocked CV
CONFIGS = {
    "first_look": dict(  # reconstructs the original conservative fit style
        scale_pos_weight=10, max_depth=6, learning_rate=0.05,
        n_estimators=300, subsample=0.8, colsample_bytree=0.8,
        _calibrate=True,
    ),
    "spw30_nocal": dict(
        scale_pos_weight=30, max_depth=6, learning_rate=0.05,
        n_estimators=300, subsample=0.8, colsample_bytree=0.8,
        _calibrate=False,
    ),
    "spw50_nocal": dict(
        scale_pos_weight=50, max_depth=5, learning_rate=0.05,
        n_estimators=400, subsample=0.85, colsample_bytree=0.8, reg_lambda=1.5,
        _calibrate=False,
    ),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def r_residues(path: Path, genes: set) -> set[tuple[str, int]]:
    d = pd.read_csv(path)
    d = d[d["pred"] == "R"]
    return {(g, int(p)) for g, p in zip(d["gene"], d["residue_pos"]) if g in genes}


def fit_predict(X, y, train_idx, params):
    from sklearn.calibration import CalibratedClassifierCV
    p = {k: v for k, v in params.items() if not k.startswith("_")}
    calibrate = params.get("_calibrate", False)
    sc = StandardScaler().fit(X[train_idx])
    Xs = sc.transform(X)
    base = XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=2, **p)
    model = CalibratedClassifierCV(base, method="sigmoid", cv=3) if calibrate else base
    model.fit(Xs[train_idx], y[train_idx])
    return model.predict_proba(Xs)[:, 1]


def blocked_cv_auprc(X, y, groups, params) -> float:
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = np.full(len(y), np.nan)
    for tr, te in sgkf.split(X, y, groups):
        if len(np.unique(y[te])) < 2:
            continue
        s = fit_predict(X, y, tr, params)
        oof[te] = s[te]
    valid = ~np.isnan(oof)
    if valid.sum() == 0 or len(np.unique(y[valid])) < 2:
        return 0.0
    return float(average_precision_score(y[valid], oof[valid]))


def within_gene_shuffle_null(scores, genes, y_test, n=N_WITHIN_GENE):
    """Permute test-positive labels within each gene; scores fixed.

    Asks: given the model's ranking, is the concentration of later-confirmed
    sites in the top ranks better than assigning the same per-gene positive
    counts at random inside each gene?
    """
    rng = np.random.default_rng(SEED)
    # evaluate on full forecast pool indices already selected by caller
    obs = average_precision_score(y_test, scores)
    null = np.empty(n)
    # build per-gene index lists
    gene_ids = np.unique(genes)
    gene_idx = {g: np.where(genes == g)[0] for g in gene_ids}
    y_work = y_test.copy()
    for i in range(n):
        y_perm = y_work.copy()
        for g, idx in gene_idx.items():
            if len(idx) < 2 or y_work[idx].sum() == 0:
                continue
            y_perm[idx] = rng.permutation(y_work[idx])
        if len(np.unique(y_perm)) < 2:
            null[i] = obs  # degenerate
        else:
            null[i] = average_precision_score(y_perm, scores)
    n_ex = int((null >= obs).sum())
    return {
        "n_permutations": n,
        "observed_auprc": float(obs),
        "null_mean": float(null.mean()),
        "null_std": float(null.std()),
        "n_exceeded": n_ex,
        "p_value": float((n_ex + 1) / (n + 1)),
        "p_value_report": (
            f"p ≤ {(1)/(n+1):.6f}" if n_ex == 0 else f"p = {(n_ex+1)/(n+1):.6f}"
        ),
        "note": (
            "Score-fixed within-gene label shuffle. Does not refit the model. "
            "Addresses pncA dominance; not a substitute for a fresh test set."
        ),
    }


def main():
    print("=" * 70)
    print("FROZEN PROTOCOL — 2021-only CV, then one 2023 look")
    print("=" * 70)
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FEAT).dropna(subset=FEATURES).reset_index(drop=True)
    geneset = set(df["gene"])
    train_pos = r_residues(WHO21, geneset)
    test_pos = r_residues(WHO23, geneset) - train_pos

    keys = list(zip(df["gene"], df["residue_pos"].astype(int)))
    in_test = np.array([k in test_pos for k in keys])
    in_train = np.array([k in train_pos for k in keys])
    # Development matrix: exclude 2023-new from all CV folds
    dev_mask = ~in_test
    y_dev = in_train.astype(int)  # positives only among remaining rows = 2021 R
    X = df[FEATURES].values.astype(float)
    groups = (
        df["gene"].astype(str) + "_" + (df["residue_pos"] // 5).astype(str)
    ).values

    print("\n[DEV] Scoring configs on 2021-only blocked CV (2023 held out)...")
    cv_scores = {}
    for name, params in CONFIGS.items():
        ap = blocked_cv_auprc(X[dev_mask], y_dev[dev_mask], groups[dev_mask], params)
        cv_scores[name] = ap
        print(f"  CV AUPRC  {name:16s}  {ap:.4f}")

    # Freeze rule: prefer first_look if within 5% of best CV — honesty bias to primary
    best = max(cv_scores, key=cv_scores.get)
    # Protocol amendment: PRIMARY remains first_look for paper; CV winner recorded
    # for future fresh-test use only.
    frozen_for_future = best
    primary = "first_look"
    print(f"\nCV winner (for future fresh test): {frozen_for_future}")
    print(f"Paper primary config (first look): {primary}")

    print("\n[TEST] Single evaluation on 2023-new for PRIMARY (first_look)...")
    train_mask = ~in_test
    y = in_train.astype(int)
    pool = ~in_train
    y_pool = in_test[pool].astype(int)
    genes_pool = df.loc[pool, "gene"].values

    s_primary = fit_predict(X, y, np.where(train_mask)[0], CONFIGS[primary])
    ap = float(average_precision_score(y_pool, s_primary[pool]))
    auc = float(roc_auc_score(y_pool, s_primary[pool]))
    order = np.argsort(-s_primary[pool])
    ranks = np.empty(pool.sum(), dtype=int)
    ranks[order] = np.arange(1, pool.sum() + 1)
    tr = ranks[y_pool == 1]
    topk = {f"top_{k}": int((tr <= k).sum()) for k in (20, 50, 100)}
    print(f"  PRIMARY AUPRC={ap:.4f} AUROC={auc:.4f} topk={topk}")
    print("  (Ranking scores — not calibrated probabilities.)")

    # baselines top-20 for the one-liner
    n = max(len(train_pos), 1)
    counts = {}
    for g, _ in train_pos:
        counts[g] = counts.get(g, 0) + 1
    gene_prior = np.array([counts.get(g, 0) / n for g in df["gene"]])
    by = {}
    for g, p in train_pos:
        by.setdefault(g, []).append(p)
    by = {g: np.array(sorted(v)) for g, v in by.items()}
    nearest = np.full(len(df), -1e9)
    for i, (g, p) in enumerate(zip(df["gene"], df["residue_pos"].astype(int))):
        if g in by:
            nearest[i] = -float(np.min(np.abs(by[g] - p)))

    def top20(scores):
        order = np.argsort(-scores[pool])
        r = np.empty(pool.sum(), dtype=int)
        r[order] = np.arange(1, pool.sum() + 1)
        return int((r[y_pool == 1] <= 20).sum()), float(average_precision_score(y_pool, scores[pool]))

    gp20, gp_ap = top20(gene_prior)
    nk20, nk_ap = top20(nearest)

    print(f"\n[NULL] Within-gene shuffle × {N_WITHIN_GENE} (scores fixed)...")
    # Focus overall + pncA-only
    null_all = within_gene_shuffle_null(s_primary[pool], genes_pool, y_pool, N_WITHIN_GENE)
    print(f"  all genes: {null_all['p_value_report']}  null_mean={null_all['null_mean']:.4f}")

    pncA = genes_pool == "pncA"
    null_p = within_gene_shuffle_null(
        s_primary[pool][pncA], genes_pool[pncA], y_pool[pncA], N_WITHIN_GENE
    )
    print(f"  pncA only: {null_p['p_value_report']}  null_mean={null_p['null_mean']:.4f}  "
          f"n_pos={int(y_pool[pncA].sum())}")

    # Optional: one look at CV winner on 2023 — labeled exploratory
    print("\n[EXPLORATORY] CV winner on same 2023 set (not primary)...")
    s_cv = fit_predict(X, y, np.where(train_mask)[0], CONFIGS[frozen_for_future])
    ap_cv = float(average_precision_score(y_pool, s_cv[pool]))
    auc_cv = float(roc_auc_score(y_pool, s_cv[pool]))
    print(f"  {frozen_for_future}: AUPRC={ap_cv:.4f} AUROC={auc_cv:.4f} — EXPLORATORY")

    out = {
        "honesty": {
            "first_look_was_git_frozen_before_tuning": False,
            "n_2023_evaluated_versions_in_session": 3,
            "versions": ["0.507 first_look", "0.670 boosted", "0.824 quality"],
            "primary": "first_look AUPRC 0.507 / 10 of 18 in top-20",
            "exploratory_not_headline": ["0.670", "0.824"],
            "script_authors": {
                "22_temporal_test.py": "repo stub extended in Cursor agent session",
                "22b_boost_temporal.py": "Cursor agent",
                "22c_temporal_quality.py": "Cursor agent",
                "22d_temporal_frozen_protocol.py": "Cursor agent (this file)",
            },
            "see_also": "analysis/results/rigorous/temporal/HONEST_REPORT.md",
        },
        "development_2021_only_cv": cv_scores,
        "frozen_config_for_future_fresh_test": frozen_for_future,
        "paper_primary_config": primary,
        "primary_2023_eval": {
            "auprc": ap,
            "auroc": auc,
            "topk": topk,
            "median_rank": float(np.median(tr)),
            "n_test": int(y_pool.sum()),
            "score_type": "ranking_score_not_probability",
            "one_liner": (
                f"The model's top 20 contained {topk['top_20']} of {int(y_pool.sum())} "
                f"later-confirmed residues, against {max(gp20, nk20)} for the best baseline "
                f"(gene_prior={gp20}, nearest_known={nk20})."
            ),
            "baselines": {
                "gene_prior": {"auprc": gp_ap, "top_20": gp20},
                "nearest_known_2021_R": {"auprc": nk_ap, "top_20": nk20},
            },
        },
        "exploratory_cv_winner_on_same_2023": {
            "config": frozen_for_future,
            "auprc": ap_cv,
            "auroc": auc_cv,
            "warning": "Same test set already peeked; not a primary result.",
        },
        "within_gene_shuffle_null": {
            "all_genes": null_all,
            "pncA_only": null_p,
        },
        "fresh_test_set": {
            "who_3rd_edition": {
                "status": "published_2026-10-30",
                "url": "https://www.who.int/publications/i/item/9789240124653",
                "garc_in_oxfordmmm_catalogues": False,
                "note": "Pin Graded Mutation List + sha256 before any new test.",
            }
        },
        "artifact_hashes": {
            "temporal_metrics.json": sha256_file(OUT / "temporal_metrics.json")
            if (OUT / "temporal_metrics.json").exists() else None,
            "this_script": sha256_file(Path(__file__)),
        },
    }
    (OUT / "temporal_frozen_protocol.json").write_text(json.dumps(out, indent=2))
    print("\nWrote", OUT / "temporal_frozen_protocol.json")
    print("\nONE-LINER:", out["primary_2023_eval"]["one_liner"])


if __name__ == "__main__":
    main()
