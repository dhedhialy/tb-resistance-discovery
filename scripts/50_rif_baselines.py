#!/usr/bin/env python3
"""RIF B1-B7 baseline harness under the frozen TB v1 splits.

This script fits only the pre-registered non-structural baselines. It does not
fit B8 (structure/pocket/stability) and does not touch the frozen split
artifacts. Everything is evaluated leave-one-major-lineage-out on the S1 folds
with HIGH-quality RIF phenotypes.

Baselines
  B1  training prevalence (constant)
  B2  lineage only (one-hot L1-L4)
  B3  training-fold WHO-2021 catalogue-variant carrier (clinical rule)
  B4  training-fold position recurrence across sublineages (homoplasy proxy)
  B5  ESM-2 650M per-residue intolerance, max over carried positions
  B6  gene + position only (rpoB coding positions, one-hot)
  B7  B3 + B4 + B5 + B6 + lineage (best non-structural combination)

Why B4 is a proxy
  The local homoplasy table was computed from assemblies that are not partitioned
  by training fold. Using it would leak test-lineage information into a feature
  that the pre-registration says must be training-fold-only. B4 therefore counts
  the number of distinct sublineages in which a position is mutated among
  *training* isolates. SUBLINEAGE_NAME is missing for ~61% of the cohort, so this
  is deliberately a coarse, conservative proxy; it is a baseline, not the final
  homoplasy feature.

Outputs (analysis/results/tb_v1/rif_baselines/)
  rif_baseline_metrics.csv       per fold x baseline
  rif_baseline_pooled.csv        pooled out-of-fold x baseline
  rif_baseline_deltas.csv        paired cluster-bootstrap B7 - baseline
  rif_baseline_predictions.parquet
  rif_baseline_bootstrap.json
  rif_baseline_permutation.json
  run_manifest.json
  RIF_BASELINES.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
SPLITS = BASE / "splits" / "tb_v1"
OUT = BASE / "analysis" / "results" / "tb_v1" / "rif_baselines"
SEED = 42
FOLDS = ["L1", "L2", "L3", "L4"]
BASELINES = ["B1_prevalence", "B2_lineage", "B3_catalogue", "B4_recurrence",
             "B5_esm2", "B6_position", "B7_combined"]


# --------------------------------------------------------------------------- #
# provenance
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=BASE, text=True
        ).strip()
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_cohort() -> pd.DataFrame:
    cols = [
        "UNIQUEID", "subject_id", "s1_fold", "sublineage", "lineage",
        "RIF_BINARY_PHENOTYPE", "RIF_PHENOTYPE_QUALITY", "RIF_MIC",
        "RIF_log2_mid", "RIF_mic_censored",
    ]
    c = pd.read_parquet(SPLITS / "s1_lineage_cohort.parquet", columns=cols)
    c = c[
        c["RIF_PHENOTYPE_QUALITY"].eq("HIGH")
        & c["RIF_BINARY_PHENOTYPE"].isin(["R", "S"])
        & c["s1_fold"].isin(FOLDS)
    ].copy()
    c["y"] = (c["RIF_BINARY_PHENOTYPE"] == "R").astype(int)
    c["mic"] = pd.to_numeric(c["RIF_log2_mid"], errors="coerce")
    c = c.reset_index(drop=True)
    return c


def load_rpob_variants(cohort: pd.DataFrame) -> pd.DataFrame:
    m = pd.read_parquet(SPLITS / "s3_s4_cohort_mutations.parquet")
    m = m[
        m["GENE"].eq("rpoB")
        & m["is_coding"]
        & m["model_eligible"]
        & m["residue_pos"].notna()
    ].copy()
    m = m[m["UNIQUEID"].isin(set(cohort["UNIQUEID"]))]
    m["residue_pos"] = m["residue_pos"].astype(int)
    m = m.drop_duplicates(["UNIQUEID", "MUTATION"])
    return m


def load_who_catalogue() -> set[str]:
    w = pd.read_csv(BASE / "data" / "who" / "who_2021_mutations.csv")
    w = w[(w["gene"].eq("rpoB")) & (w["pred"].eq("R"))]
    return set(w["mutation"].astype(str))


def load_esm2() -> dict[int, float]:
    d = pd.read_csv(BASE / "analysis" / "results" / "hotspot_model"
                    / "residue_hotspot_data.csv",
                    usecols=["gene", "residue_pos", "esm2_intolerance"])
    d = d[d["gene"].eq("rpoB")].dropna(subset=["residue_pos"])
    return {
        int(p): float(v) if np.isfinite(v) else 0.0
        for p, v in zip(d["residue_pos"], d["esm2_intolerance"])
    }


# --------------------------------------------------------------------------- #
# feature matrices
# --------------------------------------------------------------------------- #
def build_matrices(cohort: pd.DataFrame, muts: pd.DataFrame):
    id_to_row = {u: i for i, u in enumerate(cohort["UNIQUEID"])}
    muts = muts.copy()
    muts["row"] = muts["UNIQUEID"].map(id_to_row)

    var_cols = sorted(muts["MUTATION"].unique())
    var_to_col = {m: i for i, m in enumerate(var_cols)}
    V = sparse.csr_matrix(
        (np.ones(len(muts)),
         (muts["row"].values, muts["MUTATION"].map(var_to_col).values)),
        shape=(len(cohort), len(var_cols)),
    )
    V.data[:] = 1.0

    pos_cols = sorted(muts["residue_pos"].unique())
    pos_to_col = {p: i for i, p in enumerate(pos_cols)}
    P = sparse.csr_matrix(
        (np.ones(len(muts)),
         (muts["row"].values, muts["residue_pos"].map(pos_to_col).values)),
        shape=(len(cohort), len(pos_cols)),
    )
    P.data[:] = 1.0

    var_pos = (
        muts.drop_duplicates("MUTATION").set_index("MUTATION")["residue_pos"]
        .reindex(var_cols).astype(int).values
    )
    return V, P, var_cols, pos_cols, var_pos


def lineage_onehot(cohort: pd.DataFrame) -> np.ndarray:
    cat = pd.Categorical(cohort["s1_fold"], categories=FOLDS)
    return pd.get_dummies(cat).values.astype(float)


def training_position_recurrence(cohort: pd.DataFrame, P: sparse.csr_matrix,
                                 train_idx: np.ndarray, pos_cols: list[int]) -> np.ndarray:
    """Distinct training sublineages per rpoB position (homoplasy proxy)."""
    sub = cohort.iloc[train_idx]["sublineage"].values
    coo = P[train_idx].tocoo()
    if len(coo.row) == 0:
        return np.zeros(len(pos_cols))
    df = pd.DataFrame({"pos": coo.col, "sub": sub[coo.row]})
    rec = df.groupby("pos")["sub"].nunique()
    return rec.reindex(range(len(pos_cols)), fill_value=0).values.astype(float)


def make_model() -> XGBClassifier:
    return XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_lambda=1.0,
        tree_method="hist",
        n_jobs=4,
        random_state=SEED,
        eval_metric="logloss",
        scale_pos_weight=1.0,
    )


def fit_predict(X_train, y_train, X_test) -> np.ndarray:
    model = make_model()
    model.fit(X_train, y_train, verbose=False)
    return model.predict_proba(X_test)[:, 1]


def as_col(x: np.ndarray) -> sparse.csr_matrix:
    return sparse.csr_matrix(np.asarray(x, dtype=float).reshape(-1, 1))


def fit_single_feature(x_all: np.ndarray, train_idx: np.ndarray,
                       test_idx: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """Fit a one-feature XGBoost model; fall back to prevalence if constant."""
    X = as_col(x_all)
    train_vals = X[train_idx].toarray().ravel()
    if len(np.unique(train_vals)) < 2 or len(np.unique(y_train)) < 2:
        return np.full(len(test_idx), float(y_train.mean()))
    return fit_predict(X[train_idx], y_train, X[test_idx])


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def calibration_slope(y: np.ndarray, score: np.ndarray) -> float:
    eps = 1e-6
    s = np.clip(score, eps, 1 - eps)
    logit = np.log(s / (1 - s)).reshape(-1, 1)
    if np.std(logit) < 1e-12:
        return float("nan")
    lr = LogisticRegression(max_iter=1000)
    lr.fit(logit, y)
    return float(lr.coef_[0, 0])


def metric_row(y: np.ndarray, score: np.ndarray, mic: np.ndarray) -> dict:
    out = {
        "n": int(len(y)),
        "n_R": int(y.sum()),
        "n_S": int((1 - y).sum()),
        "prevalence_R": float(y.mean()) if len(y) else float("nan"),
        "mean_score_R": float(score[y == 1].mean()) if (y == 1).any() else float("nan"),
        "mean_score_S": float(score[y == 0].mean()) if (y == 0).any() else float("nan"),
    }
    if len(np.unique(y)) == 2:
        out["auroc"] = float(roc_auc_score(y, score))
        out["auprc"] = float(average_precision_score(y, score))
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")
    out["brier"] = float(brier_score_loss(y, score)) if len(np.unique(y)) == 2 else float("nan")
    out["calibration_slope"] = calibration_slope(y, score)
    mask = np.isfinite(mic) & np.isfinite(score)
    if mask.sum() >= 10 and np.std(score[mask]) > 1e-12:
        rho, p = spearmanr(score[mask], mic[mask])
        out["spearman_log2mic"] = float(rho)
        out["spearman_p"] = float(p)
        out["n_spearman"] = int(mask.sum())
    else:
        out["spearman_log2mic"] = float("nan")
        out["spearman_p"] = float("nan")
        out["n_spearman"] = int(mask.sum())
    return out


def cluster_auroc_ci(y: np.ndarray, score: np.ndarray, groups: np.ndarray,
                     n_boot: int, seed: int) -> tuple[float, float, int]:
    """Subject-cluster bootstrap using multiplicity weights (no row expansion)."""
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan"), 0
    if np.std(score) < 1e-12:
        # A constant score has AUROC 0.5 by definition; the bootstrap is degenerate.
        return 0.5, 0.5, 0
    G = int(groups.max()) + 1
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, G, G), minlength=G)
        w = counts[groups].astype(float)
        if len(np.unique(y[w > 0])) < 2:
            continue
        vals.append(roc_auc_score(y, score, sample_weight=w))
    if not vals:
        return float("nan"), float("nan"), 0
    return (float(np.percentile(vals, 2.5)),
            float(np.percentile(vals, 97.5)), len(vals))


def cluster_paired_delta(y: np.ndarray, score_a: np.ndarray, score_b: np.ndarray,
                         groups: np.ndarray, n_boot: int,
                         seed: int) -> dict:
    """Paired subject-cluster bootstrap of AUROC(score_a) - AUROC(score_b)."""
    if len(np.unique(y)) < 2:
        return {"delta": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "p_delta_le_0": float("nan"),
                "n_boot": 0}
    obs = roc_auc_score(y, score_a) - roc_auc_score(y, score_b)
    G = int(groups.max()) + 1
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, G, G), minlength=G)
        w = counts[groups].astype(float)
        if len(np.unique(y[w > 0])) < 2:
            continue
        vals.append(
            roc_auc_score(y, score_a, sample_weight=w)
            - roc_auc_score(y, score_b, sample_weight=w)
        )
    if not vals:
        return {"delta": float(obs), "ci_low": float("nan"),
                "ci_high": float("nan"), "p_delta_le_0": float("nan"),
                "n_boot": 0}
    vals = np.asarray(vals)
    return {
        "delta": float(obs),
        "ci_low": float(np.percentile(vals, 2.5)),
        "ci_high": float(np.percentile(vals, 97.5)),
        "p_delta_le_0": float((np.sum(vals <= 0) + 1) / (len(vals) + 1)),
        "n_boot": int(len(vals)),
    }


def cluster_spearman_ci(score: np.ndarray, mic: np.ndarray, groups: np.ndarray,
                        n_boot: int, seed: int) -> tuple[float, float, int]:
    mask = np.isfinite(mic)
    score, mic, groups = score[mask], mic[mask], groups[mask]
    if len(score) < 10 or np.std(score) < 1e-12:
        return float("nan"), float("nan"), 0
    # precompute row indices per subject
    order = np.argsort(groups)
    sorted_groups = groups[order]
    boundaries = np.searchsorted(sorted_groups, np.arange(groups.max() + 2))
    idx_by_group = [order[boundaries[g]:boundaries[g + 1]]
                    for g in range(int(groups.max()) + 1)]
    G = len(idx_by_group)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        drawn = rng.integers(0, G, G)
        idx = np.concatenate([idx_by_group[g] for g in drawn])
        if len(np.unique(score[idx])) < 2:
            continue
        rho = spearmanr(score[idx], mic[idx]).statistic
        if np.isfinite(rho):
            vals.append(rho)
    if not vals:
        return float("nan"), float("nan"), 0
    return (float(np.percentile(vals, 2.5)),
            float(np.percentile(vals, 97.5)), len(vals))


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="RIF B1-B7 baseline harness.")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--folds", nargs="*", default=FOLDS)
    ap.add_argument("--quick", action="store_true",
                    help="One fold, few bootstraps/permutations.")
    args = ap.parse_args()
    if args.quick:
        args.folds = ["L1"]
        args.n_boot = 50
        args.n_perm = 10
    args.out.mkdir(parents=True, exist_ok=True)

    print("Loading frozen cohort and rpoB variants ...")
    cohort = load_cohort()
    muts = load_rpob_variants(cohort)
    who = load_who_catalogue()
    esm = load_esm2()
    V, P, var_cols, pos_cols, var_pos = build_matrices(cohort, muts)
    L = lineage_onehot(cohort)
    pos_esm = np.array([esm.get(p, 0.0) for p in pos_cols])
    var_is_catalogue = np.array([m in who for m in var_cols])

    print(f"  cohort: {len(cohort)} isolates, {cohort['subject_id'].nunique()} subjects")
    print(f"  rpoB coding variants: {len(var_cols)}; positions: {len(pos_cols)}")
    print(f"  WHO-2021 rpoB R catalogue: {len(who)}; observed in cohort: "
          f"{int(var_is_catalogue.sum())}")

    # subject cluster codes for bootstrap
    subj_codes = pd.Categorical(cohort["subject_id"]).codes.astype(int)
    y_all = cohort["y"].values
    mic_all = cohort["mic"].values

    pred_rows: list[dict] = []
    metric_rows: list[dict] = []
    delta_rows: list[dict] = []
    bootstrap: dict = {}
    perm_store: dict = {}

    # for pooled out-of-fold predictions
    oof = {b: np.full(len(cohort), np.nan) for b in BASELINES}

    for fold in args.folds:
        print(f"\n=== held-out {fold} ===")
        test_mask = cohort["s1_fold"].eq(fold).values
        train_idx = np.where(~test_mask)[0]
        test_idx = np.where(test_mask)[0]
        y_train, y_test = y_all[train_idx], y_all[test_idx]
        mic_test = mic_all[test_idx]
        groups_test = subj_codes[test_idx]
        print(f"  train {len(train_idx)} ({y_train.mean():.3f} R) | "
              f"test {len(test_idx)} ({y_test.mean():.3f} R)")

        # --- B1 ---
        b1 = np.full(len(test_idx), y_train.mean())

        # --- B2 ---
        X2 = sparse.csr_matrix(L)
        b2 = fit_predict(X2[train_idx], y_train, X2[test_idx])

        # --- B3 training-fold catalogue carrier ---
        train_var_present = np.asarray(V[train_idx].sum(axis=0)).ravel() > 0
        cat_mask = var_is_catalogue & train_var_present
        if cat_mask.any():
            b3_all = np.asarray(V[:, cat_mask].max(axis=1).todense()).ravel()
        else:
            b3_all = np.zeros(len(cohort))
        b3 = fit_single_feature(b3_all, train_idx, test_idx, y_train)

        # --- B4 training-fold position recurrence ---
        pos_rec = training_position_recurrence(cohort, P, train_idx, pos_cols)
        b4_all = np.asarray(P.multiply(pos_rec).max(axis=1).todense()).ravel()
        b4 = fit_single_feature(b4_all, train_idx, test_idx, y_train)

        # --- B5 ESM-2 ---
        b5_all = np.asarray(P.multiply(pos_esm).max(axis=1).todense()).ravel()
        b5 = fit_single_feature(b5_all, train_idx, test_idx, y_train)

        # --- B6 position one-hot ---
        train_pos_present = np.asarray(P[train_idx].sum(axis=0)).ravel() > 0
        X6 = P[:, train_pos_present]
        b6 = fit_predict(X6[train_idx], y_train, X6[test_idx])

        # --- B7 combined ---
        X7 = sparse.hstack([
            as_col(b3_all), as_col(b4_all), as_col(b5_all),
            X6, sparse.csr_matrix(L),
        ], format="csr")
        b7 = fit_predict(X7[train_idx], y_train, X7[test_idx])

        scores = {
            "B1_prevalence": b1,
            "B2_lineage": b2,
            "B3_catalogue": b3,
            "B4_recurrence": b4,
            "B5_esm2": b5,
            "B6_position": b6,
            "B7_combined": b7,
        }
        for b, s in scores.items():
            oof[b][test_idx] = s

        # metrics + bootstrap
        for b, s in scores.items():
            row = {"baseline": b, "fold": fold, **metric_row(y_test, s, mic_test)}
            lo, hi, n_ok = cluster_auroc_ci(
                y_test, s, groups_test, args.n_boot,
                SEED + 1000 * FOLDS.index(fold),
            )
            row["auroc_ci_low"] = lo
            row["auroc_ci_high"] = hi
            row["auroc_ci_n"] = n_ok
            metric_rows.append(row)
            bootstrap[f"{fold}:{b}"] = {
                "auroc_ci95": [lo, hi], "n_boot": n_ok,
            }
            if b == "B7_combined":
                slo, shi, sn = cluster_spearman_ci(
                    s, mic_test, groups_test, max(200, args.n_boot // 2),
                    SEED + 7,
                )
                bootstrap[f"{fold}:{b}"]["spearman_ci95"] = [slo, shi]
                bootstrap[f"{fold}:{b}"]["spearman_ci_n"] = sn
            print(f"  {b:16s} AUROC {row['auroc']:.3f} "
                  f"[{lo:.3f},{hi:.3f}]  AUPRC {row['auprc']:.3f}  "
                  f"rho {row['spearman_log2mic']:.3f}")

        # paired deltas vs B7
        for b in BASELINES:
            if b == "B7_combined":
                continue
            d = cluster_paired_delta(
                y_test, scores["B7_combined"], scores[b], groups_test,
                args.n_boot, SEED + 11,
            )
            delta_rows.append({"fold": fold, "baseline": b, **d})
            print(f"  B7 - {b:16s} dAUROC {d['delta']:+.3f} "
                  f"[{d['ci_low']:+.3f},{d['ci_high']:+.3f}] "
                  f"p(d<=0)={d['p_delta_le_0']:.4f}")

        # unmatched permutation null for B7 (train labels permuted, test fixed)
        if args.n_perm > 0:
            obs = roc_auc_score(y_test, b7)
            null = []
            rng = np.random.default_rng(SEED + 100 + FOLDS.index(fold))
            for _ in range(args.n_perm):
                yp = rng.permutation(y_train)
                sp = fit_predict(X7[train_idx], yp, X7[test_idx])
                null.append(float(roc_auc_score(y_test, sp)))
            null = np.asarray(null)
            p = float((np.sum(null >= obs) + 1) / (len(null) + 1))
            perm_store[fold] = {
                "observed_auroc": float(obs),
                "null_auroc": null.tolist(),
                "null_mean": float(null.mean()),
                "null_q95": float(np.percentile(null, 95)),
                "p_unmatched": p,
                "n_perm": int(len(null)),
            }
            print(f"  B7 permutation null: mean {null.mean():.3f}, "
                  f"q95 {np.percentile(null, 95):.3f}, p={p:.4f}")

    # pooled out-of-fold metrics
    print("\n=== pooled out-of-fold ===")
    pooled_rows = []
    for b in BASELINES:
        s = oof[b]
        mask = np.isfinite(s)
        row = {"baseline": b, **metric_row(y_all[mask], s[mask], mic_all[mask])}
        lo, hi, n_ok = cluster_auroc_ci(
            y_all[mask], s[mask], subj_codes[mask], args.n_boot, SEED + 3
        )
        row["auroc_ci_low"] = lo
        row["auroc_ci_high"] = hi
        row["auroc_ci_n"] = n_ok
        pooled_rows.append(row)
        bootstrap[f"pooled:{b}"] = {"auroc_ci95": [lo, hi], "n_boot": n_ok}
        print(f"  {b:16s} AUROC {row['auroc']:.3f} [{lo:.3f},{hi:.3f}]  "
              f"AUPRC {row['auprc']:.3f}  rho {row['spearman_log2mic']:.3f}")

    # pooled paired deltas
    mask = np.isfinite(oof["B7_combined"])
    for b in BASELINES:
        if b == "B7_combined":
            continue
        d = cluster_paired_delta(
            y_all[mask], oof["B7_combined"][mask], oof[b][mask],
            subj_codes[mask], args.n_boot, SEED + 13,
        )
        delta_rows.append({"fold": "pooled", "baseline": b, **d})

    # save
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(args.out / "rif_baseline_metrics.csv", index=False)
    pooled = pd.DataFrame(pooled_rows)
    pooled.to_csv(args.out / "rif_baseline_pooled.csv", index=False)
    fold_mean = (
        metrics.groupby("baseline", sort=False)
        .agg(
            mean_auroc=("auroc", "mean"),
            mean_auprc=("auprc", "mean"),
            mean_spearman=("spearman_log2mic", "mean"),
            min_auroc=("auroc", "min"),
            max_auroc=("auroc", "max"),
            n_folds=("fold", "nunique"),
        )
        .reset_index()
    )
    fold_mean.to_csv(args.out / "rif_baseline_fold_mean.csv", index=False)
    deltas = pd.DataFrame(delta_rows)
    deltas.to_csv(args.out / "rif_baseline_deltas.csv", index=False)

    pred = pd.DataFrame({
        "UNIQUEID": np.tile(cohort["UNIQUEID"].values, len(BASELINES)),
        "subject_id": np.tile(cohort["subject_id"].values, len(BASELINES)),
        "s1_fold": np.tile(cohort["s1_fold"].values, len(BASELINES)),
        "y": np.tile(y_all, len(BASELINES)),
        "mic_log2": np.tile(mic_all, len(BASELINES)),
        "baseline": np.repeat(BASELINES, len(cohort)),
        "score": np.concatenate([oof[b] for b in BASELINES]),
    })
    pred.to_parquet(args.out / "rif_baseline_predictions.parquet", index=False)

    (args.out / "rif_baseline_bootstrap.json").write_text(
        json.dumps(bootstrap, indent=2), encoding="utf-8"
    )
    (args.out / "rif_baseline_permutation.json").write_text(
        json.dumps(perm_store, indent=2), encoding="utf-8"
    )

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "script": str(Path(__file__).relative_to(BASE)),
        "script_sha256": sha256_file(Path(__file__)),
        "python": sys.version,
        "platform": platform.platform(),
        "folds": args.folds,
        "n_boot": args.n_boot,
        "n_perm": args.n_perm,
        "seed": SEED,
        "cohort": {
            "n": int(len(cohort)),
            "n_subjects": int(cohort["subject_id"].nunique()),
            "n_R": int(y_all.sum()),
            "n_S": int((1 - y_all).sum()),
        },
        "features": {
            "rpoB_coding_variants": int(len(var_cols)),
            "rpoB_positions": int(len(pos_cols)),
            "who_2021_rpoB_R": int(len(who)),
            "who_observed_in_cohort": int(var_is_catalogue.sum()),
            "esm2_positions_with_score": int((pos_esm > 0).sum()),
        },
        "inputs": {
            str(p.relative_to(BASE)): sha256_file(p)
            for p in [
                SPLITS / "s1_lineage_cohort.parquet",
                SPLITS / "s3_s4_cohort_mutations.parquet",
                BASE / "data" / "who" / "who_2021_mutations.csv",
                BASE / "analysis" / "results" / "hotspot_model"
                / "residue_hotspot_data.csv",
                BASE / "PRE_REGISTRATION.md",
            ]
        },
        "notes": [
            "B4 uses training-fold sublineage recurrence, not the assembly-based "
            "homoplasy table, because that table is not partitioned by fold.",
            "B7 is the fixed union B3+B4+B5+B6+lineage; no test-fold tuning.",
            "Permutation null permutes training labels only; test labels fixed.",
        ],
    }
    (args.out / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
