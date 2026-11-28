#!/usr/bin/env python3
"""INH and MXF B1-B7 baseline harness on the frozen TB v1 S1 lineage folds.

Extends the RIF harness in scripts/50_rif_baselines.py without changing its
definitions:
  B1  training prevalence (constant)
  B2  lineage only (one-hot L1-L4)
  B3  training-fold WHO-2021 catalogue-variant carrier (clinical rule)
  B4  training-fold position recurrence across sublineages (homoplasy proxy)
  B5  ESM-2 650M per-residue intolerance, max over carried positions
  B6  gene + position only (one-hot)
  B7  B3 + B4 + B5 + B6 + lineage

Gene panels
  INH: katG, inhA
  MXF: gyrA, gyrB

Feature-position rule (fixed before the full run):
  coding variant -> amino-acid residue position
  promoter/intergenic eligible variant -> nucleotide POSITION (negative upstream)
The gene is part of every key, so katG:315 and inhA:315 cannot collide.
Promoter positions enter B4/B6; they cannot enter B3 (no WHO-2021 INH promoter
R entries) and contribute 0.0 to B5 (no residue to score). This is a documented
extension choice, not a result-dependent one.

Lineage-marker exclusion (required by the no-"any mutation" rule):
  PRE_REGISTRATION.md names four near-universal lineage-marking variants:
  gyrA E21Q, gyrA G668D, gyrA S95T, katG R463L. They are excluded from the
  position-based B4/B5/B6 inputs. Otherwise the max-over-carried-positions
  aggregation collapses to a gene-level "any mutation" proxy, which the
  pre-registration bans. They remain in the raw mutation table and are not
  used as features. B3 already ignores them because WHO-2021 calls them S.

No structural features are used. B8 is not fit: Stage 0.5 failed its frozen
pre-gate (analysis/results/stage0_5/STAGE0_5_REPORT.md).

Usage:
  python3 scripts/52_inh_mxf_baselines.py --drug INH --quick
  python3 scripts/52_inh_mxf_baselines.py --drug MXF --quick
  python3 scripts/52_inh_mxf_baselines.py --drug both
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parents[1]
SPLITS = BASE / "splits" / "tb_v1"
OUT_ROOT = BASE / "analysis" / "results" / "tb_v1"
FOLDS = ["L1", "L2", "L3", "L4"]
DRUGS = {
    "INH": {"genes": ["katG", "inhA"], "prefix": "inh"},
    "MXF": {"genes": ["gyrA", "gyrB"], "prefix": "mxf"},
}
# Named in PRE_REGISTRATION.md as near-universal lineage-marking variants.
LINEAGE_MARKERS = {
    ("gyrA", "E21Q"), ("gyrA", "G668D"), ("gyrA", "S95T"),
    ("katG", "R463L"),
}


def load_rif():
    path = BASE / "scripts" / "50_rif_baselines.py"
    spec = importlib.util.spec_from_file_location("rif_baselines", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RIF = load_rif()


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_cohort(drug: str) -> pd.DataFrame:
    q = f"{drug}_PHENOTYPE_QUALITY"
    b = f"{drug}_BINARY_PHENOTYPE"
    cols = [
        "UNIQUEID", "subject_id", "s1_fold", "sublineage", "lineage",
        b, q, f"{drug}_MIC", f"{drug}_log2_mid", f"{drug}_mic_censored",
    ]
    c = pd.read_parquet(SPLITS / "s1_lineage_cohort.parquet", columns=cols)
    c = c[
        c[q].eq("HIGH")
        & c[b].isin(["R", "S"])
        & c["s1_fold"].isin(FOLDS)
    ].copy()
    c["y"] = (c[b] == "R").astype(int)
    c["mic"] = pd.to_numeric(c[f"{drug}_log2_mid"], errors="coerce")
    return c.reset_index(drop=True)


def load_variants(cohort: pd.DataFrame, genes: list[str]) -> tuple[pd.DataFrame, int]:
    m = pd.read_parquet(SPLITS / "s3_s4_cohort_mutations.parquet")
    m = m[m["GENE"].isin(genes) & m["model_eligible"]].copy()
    m = m[m["UNIQUEID"].isin(set(cohort["UNIQUEID"]))]
    m = m[m["MUTATION"].notna()].copy()
    # Coding variants use the amino-acid position; promoter/intergenic eligible
    # variants use the nucleotide POSITION (negative upstream of the CDS).
    m["feature_pos"] = np.where(
        m["is_coding"] & m["residue_pos"].notna(),
        m["residue_pos"],
        m["POSITION"],
    )
    m = m[m["feature_pos"].notna()].copy()
    m["feature_pos"] = m["feature_pos"].astype(float)
    m["feature_key"] = m["GENE"] + ":" + m["feature_pos"].map(lambda x: f"{x:g}")
    m["variant_key"] = m["GENE"] + ":" + m["MUTATION"].astype(str)
    marker_keys = {f"{g}:{mut}" for g, mut in LINEAGE_MARKERS}
    n_markers_excluded = int(m["variant_key"].isin(marker_keys).sum())
    m = m[~m["variant_key"].isin(marker_keys)]
    m = m.drop_duplicates(["UNIQUEID", "variant_key"])
    return m, n_markers_excluded


def load_who_catalogue(drug: str, genes: list[str]) -> set[tuple[str, str]]:
    w = pd.read_csv(BASE / "data" / "who" / "who_2021_mutations.csv")
    w = w[
        w["gene"].isin(genes)
        & w["pred"].eq("R")
        & w["drug"].astype(str).str.contains(drug, na=False)
    ].drop_duplicates(["gene", "mutation"])
    return set(zip(w["gene"], w["mutation"]))


def load_esm2(genes: list[str]) -> dict[tuple[str, int], float]:
    d = pd.read_csv(
        BASE / "analysis" / "results" / "hotspot_model" / "residue_hotspot_data.csv",
        usecols=["gene", "residue_pos", "esm2_intolerance"],
    )
    d = d[d["gene"].isin(genes)].dropna(subset=["residue_pos"])
    return {
        (g, int(p)): float(v) if np.isfinite(v) else 0.0
        for g, p, v in zip(d["gene"], d["residue_pos"], d["esm2_intolerance"])
    }


def feature_sort_key(key: str) -> tuple[str, float]:
    g, p = key.split(":", 1)
    return g, float(p)


def build_matrices(cohort: pd.DataFrame, muts: pd.DataFrame):
    id_to_row = {u: i for i, u in enumerate(cohort["UNIQUEID"])}
    muts = muts.copy()
    muts["row"] = muts["UNIQUEID"].map(id_to_row)
    muts = muts[muts["row"].notna()].copy()
    muts["row"] = muts["row"].astype(int)

    var_keys = sorted(muts["variant_key"].unique())
    var_to_col = {k: i for i, k in enumerate(var_keys)}
    V = sparse.csr_matrix(
        (np.ones(len(muts)),
         (muts["row"].values, muts["variant_key"].map(var_to_col).values)),
        shape=(len(cohort), len(var_keys)),
    )
    V.data[:] = 1.0

    pos_keys = sorted(muts["feature_key"].unique(), key=feature_sort_key)
    pos_to_col = {k: i for i, k in enumerate(pos_keys)}
    P = sparse.csr_matrix(
        (np.ones(len(muts)),
         (muts["row"].values, muts["feature_key"].map(pos_to_col).values)),
        shape=(len(cohort), len(pos_keys)),
    )
    P.data[:] = 1.0
    return V, P, var_keys, pos_keys


def esm_vector(pos_keys: list[str], esm: dict[tuple[str, int], float]) -> np.ndarray:
    out = []
    for key in pos_keys:
        g, p = key.split(":", 1)
        pf = float(p)
        out.append(esm.get((g, int(pf)), 0.0) if pf == int(pf) else 0.0)
    return np.asarray(out, dtype=float)


# --------------------------------------------------------------------------- #
# one drug
# --------------------------------------------------------------------------- #
def run_drug(drug: str, args) -> None:
    cfg = DRUGS[drug]
    genes, prefix = cfg["genes"], cfg["prefix"]
    out = OUT_ROOT / f"{prefix}_baselines"
    out.mkdir(parents=True, exist_ok=True)
    n_boot = 50 if args.quick else args.n_boot
    n_perm = 10 if args.quick else args.n_perm

    print(f"\n########## {drug}: {', '.join(genes)} ##########")
    cohort = load_cohort(drug)
    muts, n_markers_excluded = load_variants(cohort, genes)
    who = load_who_catalogue(drug, genes)
    esm = load_esm2(genes)
    V, P, var_keys, pos_keys = build_matrices(cohort, muts)
    L = RIF.lineage_onehot(cohort)
    pos_esm = esm_vector(pos_keys, esm)
    var_is_catalogue = np.array([
        tuple(k.split(":", 1)) in who for k in var_keys
    ])
    print(f"  cohort: {len(cohort)} isolates, {cohort['subject_id'].nunique()} subjects")
    print(f"  variants: {len(var_keys)}; positions: {len(pos_keys)}")
    print(f"  lineage-marker rows excluded: {n_markers_excluded}")
    print(f"  WHO-2021 {drug} R catalogue: {len(who)}; observed in cohort: "
          f"{int(var_is_catalogue.sum())}")

    fold_power = {}
    for fold in FOLDS:
        mask = cohort["s1_fold"].eq(fold).values
        n_r = int(cohort.loc[mask, "y"].sum())
        n_s = int(mask.sum() - n_r)
        fold_power[fold] = {
            "n_R": n_r, "n_S": n_s,
            "powered": bool(n_r >= 50 and n_s >= 50),
        }
    folds = FOLDS
    if args.quick:
        folds = [next(f for f in FOLDS if fold_power[f]["powered"])]

    subj_codes = pd.Categorical(cohort["subject_id"]).codes.astype(int)
    y_all = cohort["y"].values
    mic_all = cohort["mic"].values

    pred_rows: list[dict] = []
    metric_rows: list[dict] = []
    delta_rows: list[dict] = []
    bootstrap: dict = {}
    perm_store: dict = {}
    oof = {b: np.full(len(cohort), np.nan) for b in RIF.BASELINES}

    for fold in folds:
        print(f"\n=== held-out {fold} ===")
        test_mask = cohort["s1_fold"].eq(fold).values
        train_idx = np.where(~test_mask)[0]
        test_idx = np.where(test_mask)[0]
        y_train, y_test = y_all[train_idx], y_all[test_idx]
        mic_test = mic_all[test_idx]
        groups_test = subj_codes[test_idx]
        powered = fold_power[fold]["powered"]
        print(f"  train {len(train_idx)} ({y_train.mean():.3f} R) | "
              f"test {len(test_idx)} ({y_test.mean():.3f} R) | "
              f"powered={powered}")

        b1 = np.full(len(test_idx), y_train.mean())
        X2 = sparse.csr_matrix(L)
        b2 = RIF.fit_predict(X2[train_idx], y_train, X2[test_idx])

        train_var_present = np.asarray(V[train_idx].sum(axis=0)).ravel() > 0
        cat_mask = var_is_catalogue & train_var_present
        if cat_mask.any():
            b3_all = np.asarray(V[:, cat_mask].max(axis=1).todense()).ravel()
        else:
            b3_all = np.zeros(len(cohort))
        b3 = RIF.fit_single_feature(b3_all, train_idx, test_idx, y_train)

        # B4 is only defined when the training fold has at least two distinct
        # sublineages AND the mutated positions differ in recurrence. Otherwise
        # the max-over-positions feature degenerates to a gene-level "any
        # mutation" indicator, which PRE_REGISTRATION.md bans. In that case B4
        # is set to a constant and dropped from B7 rather than smuggled in.
        train_sub = cohort.iloc[train_idx]["sublineage"]
        pos_rec = RIF.training_position_recurrence(
            cohort, P, train_idx, pos_keys
        )
        mutated_rec = pos_rec[pos_rec > 0]
        b4_defined = (
            train_sub.nunique() >= 2
            and len(np.unique(mutated_rec)) >= 2
        )
        if b4_defined:
            b4_all = np.asarray(P.multiply(pos_rec).max(axis=1).todense()).ravel()
            b4 = RIF.fit_single_feature(b4_all, train_idx, test_idx, y_train)
            b4_reason = "defined"
        else:
            b4_all = np.zeros(len(cohort))
            b4 = np.full(len(test_idx), y_train.mean())
            b4_reason = (
                "undefined: fewer than 2 distinct training sublineages"
                if train_sub.nunique() < 2
                else "undefined: no recurrence variation across mutated positions"
            )
        fold_power[fold]["b4_defined"] = bool(b4_defined)
        fold_power[fold]["b4_reason"] = b4_reason
        print(f"  B4 status: {b4_reason}")

        b5_all = np.asarray(P.multiply(pos_esm).max(axis=1).todense()).ravel()
        b5 = RIF.fit_single_feature(b5_all, train_idx, test_idx, y_train)

        train_pos_present = np.asarray(P[train_idx].sum(axis=0)).ravel() > 0
        X6 = P[:, train_pos_present]
        b6 = RIF.fit_predict(X6[train_idx], y_train, X6[test_idx])

        X7 = sparse.hstack([
            RIF.as_col(b3_all), RIF.as_col(b4_all), RIF.as_col(b5_all),
            X6, sparse.csr_matrix(L),
        ], format="csr")
        b7 = RIF.fit_predict(X7[train_idx], y_train, X7[test_idx])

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
        if not b4_defined:
            # Undefined B4 is not a model. Mark it missing so it cannot be
            # mistaken for a constant 0.500 baseline downstream.
            oof["B4_recurrence"][test_idx] = np.nan

        for b, s in scores.items():
            row = {
                "drug": drug, "baseline": b, "fold": fold, "powered": powered,
                "b4_defined": bool(b4_defined),
                **RIF.metric_row(y_test, s, mic_test),
            }
            lo, hi, n_ok = RIF.cluster_auroc_ci(
                y_test, s, groups_test, n_boot,
                RIF.SEED + 1000 * FOLDS.index(fold),
            )
            row["auroc_ci_low"] = lo
            row["auroc_ci_high"] = hi
            row["auroc_ci_n"] = n_ok
            if b == "B4_recurrence" and not b4_defined:
                for k in [
                    "auroc", "auprc", "brier", "calibration_slope",
                    "spearman_log2mic", "spearman_p", "mean_score_R",
                    "mean_score_S", "auroc_ci_low", "auroc_ci_high",
                ]:
                    row[k] = float("nan")
                row["auroc_ci_n"] = 0
                metric_rows.append(row)
                bootstrap[f"{fold}:{b}"] = {
                    "auroc_ci95": None, "n_boot": 0, "defined": False,
                }
                print(f"  {b:16s} undefined (constant; excluded)")
                continue
            metric_rows.append(row)
            bootstrap[f"{fold}:{b}"] = {
                "auroc_ci95": [lo, hi], "n_boot": n_ok,
            }
            if b == "B7_combined":
                slo, shi, sn = RIF.cluster_spearman_ci(
                    s, mic_test, groups_test, max(200, n_boot // 2),
                    RIF.SEED + 7,
                )
                bootstrap[f"{fold}:{b}"]["spearman_ci95"] = [slo, shi]
                bootstrap[f"{fold}:{b}"]["spearman_ci_n"] = sn
            print(f"  {b:16s} AUROC {row['auroc']:.3f} "
                  f"[{lo:.3f},{hi:.3f}]  AUPRC {row['auprc']:.3f}  "
                  f"rho {row['spearman_log2mic']:.3f}")

        for b in RIF.BASELINES:
            if b == "B7_combined":
                continue
            if b == "B4_recurrence" and not b4_defined:
                continue
            d = RIF.cluster_paired_delta(
                y_test, scores["B7_combined"], scores[b], groups_test,
                n_boot, RIF.SEED + 11,
            )
            delta_rows.append({
                "drug": drug, "fold": fold, "baseline": b,
                "powered": powered, **d,
            })
            print(f"  B7 - {b:16s} dAUROC {d['delta']:+.3f} "
                  f"[{d['ci_low']:+.3f},{d['ci_high']:+.3f}] "
                  f"p(d<=0)={d['p_delta_le_0']:.4f}")

        if n_perm > 0:
            obs = roc_auc_score(y_test, b7)
            null = []
            rng = np.random.default_rng(RIF.SEED + 100 + FOLDS.index(fold))
            for _ in range(n_perm):
                yp = rng.permutation(y_train)
                sp = RIF.fit_predict(X7[train_idx], yp, X7[test_idx])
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
                "powered": powered,
            }
            print(f"  B7 permutation null: mean {null.mean():.3f}, "
                  f"q95 {np.percentile(null, 95):.3f}, p={p:.4f}")

    print("\n=== pooled out-of-fold (secondary) ===")
    pooled_rows = []
    for b in RIF.BASELINES:
        s = oof[b]
        mask = np.isfinite(s)
        row = {
            "drug": drug, "baseline": b,
            **RIF.metric_row(y_all[mask], s[mask], mic_all[mask]),
        }
        lo, hi, n_ok = RIF.cluster_auroc_ci(
            y_all[mask], s[mask], subj_codes[mask], n_boot, RIF.SEED + 3
        )
        row["auroc_ci_low"] = lo
        row["auroc_ci_high"] = hi
        row["auroc_ci_n"] = n_ok
        pooled_rows.append(row)
        bootstrap[f"pooled:{b}"] = {"auroc_ci95": [lo, hi], "n_boot": n_ok}
        print(f"  {b:16s} AUROC {row['auroc']:.3f} [{lo:.3f},{hi:.3f}]  "
              f"AUPRC {row['auprc']:.3f}  rho {row['spearman_log2mic']:.3f}")

    mask = np.isfinite(oof["B7_combined"])
    for b in RIF.BASELINES:
        if b == "B7_combined":
            continue
        # B4 is missing on folds where it is undefined; compare on the rows
        # where both scores exist.
        mask_b = mask & np.isfinite(oof[b])
        d = RIF.cluster_paired_delta(
            y_all[mask_b], oof["B7_combined"][mask_b], oof[b][mask_b],
            subj_codes[mask_b], n_boot, RIF.SEED + 13,
        )
        delta_rows.append({
            "drug": drug, "fold": "pooled", "baseline": b,
            "powered": None, **d,
        })

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(out / f"{prefix}_baseline_metrics.csv", index=False)
    pooled = pd.DataFrame(pooled_rows)
    pooled.to_csv(out / f"{prefix}_baseline_pooled.csv", index=False)
    fold_mean = (
        metrics.groupby("baseline", sort=False)
        .agg(
            mean_auroc=("auroc", "mean"),
            mean_auprc=("auprc", "mean"),
            mean_spearman=("spearman_log2mic", "mean"),
            min_auroc=("auroc", "min"),
            max_auroc=("auroc", "max"),
            n_folds=("fold", "nunique"),
            n_powered=("powered", "sum"),
            n_defined=("auroc", "count"),
        )
        .reset_index()
    )
    fold_mean.to_csv(out / f"{prefix}_baseline_fold_mean.csv", index=False)
    deltas = pd.DataFrame(delta_rows)
    deltas.to_csv(out / f"{prefix}_baseline_deltas.csv", index=False)

    pred = pd.DataFrame({
        "UNIQUEID": np.tile(cohort["UNIQUEID"].values, len(RIF.BASELINES)),
        "subject_id": np.tile(cohort["subject_id"].values, len(RIF.BASELINES)),
        "s1_fold": np.tile(cohort["s1_fold"].values, len(RIF.BASELINES)),
        "y": np.tile(y_all, len(RIF.BASELINES)),
        "mic_log2": np.tile(mic_all, len(RIF.BASELINES)),
        "baseline": np.repeat(RIF.BASELINES, len(cohort)),
        "score": np.concatenate([oof[b] for b in RIF.BASELINES]),
    })
    pred.to_parquet(out / f"{prefix}_baseline_predictions.parquet", index=False)

    (out / f"{prefix}_baseline_bootstrap.json").write_text(
        json.dumps(bootstrap, indent=2), encoding="utf-8"
    )
    (out / f"{prefix}_baseline_permutation.json").write_text(
        json.dumps(perm_store, indent=2), encoding="utf-8"
    )

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "drug": drug,
        "genes": genes,
        "git_commit": RIF.git_commit(),
        "script": str(Path(__file__).relative_to(BASE)),
        "script_sha256": RIF.sha256_file(Path(__file__)),
        "python": sys.version,
        "platform": platform.platform(),
        "folds": folds,
        "n_boot": n_boot,
        "n_perm": n_perm,
        "seed": RIF.SEED,
        "cohort": {
            "n": int(len(cohort)),
            "n_subjects": int(cohort["subject_id"].nunique()),
            "n_R": int(y_all.sum()),
            "n_S": int((1 - y_all).sum()),
        },
        "fold_power": fold_power,
        "b4_undefined_folds": [
            f for f in FOLDS if not fold_power[f].get("b4_defined", True)
        ],
        "features": {
            "variants": int(len(var_keys)),
            "positions": int(len(pos_keys)),
            "who_2021_R": int(len(who)),
            "who_observed_in_cohort": int(var_is_catalogue.sum()),
            "esm2_positions_with_score": int((pos_esm > 0).sum()),
            "promoter_positions": int(sum(
                1 for k in pos_keys if float(k.split(":", 1)[1]) < 0
            )),
            "lineage_marker_rows_excluded": int(n_markers_excluded),
        },
        "inputs": {
            str(p.relative_to(BASE)): RIF.sha256_file(p)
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
            "B7 is the fixed union B3+B4+B5+B6+lineage; no test-fold tuning. "
            "Where B4 is undefined it contributes a zero column and is omitted "
            "from the B7 comparison.",
            "Coding variants use residue position; promoter/intergenic eligible "
            "variants use nucleotide POSITION. Gene is part of every key.",
            "Promoter positions enter B4/B6 only; B3 has no WHO-2021 promoter R "
            "entries and B5 has no residue to score.",
            "The four near-universal lineage markers named in PRE_REGISTRATION.md "
            "(gyrA E21Q/G668D/S95T, katG R463L) are excluded from B4/B5/B6 so "
            "the max-over-positions aggregation cannot become an 'any mutation' "
            "proxy.",
            "No structural features; B8 is not fit because Stage 0.5 failed.",
        ],
    }
    (out / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"\nWrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="INH/MXF B1-B7 baseline harness (no structural features)."
    )
    ap.add_argument("--drug", choices=["INH", "MXF", "both"], default="both")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--quick", action="store_true",
                    help="One fold, few bootstraps/permutations.")
    args = ap.parse_args()
    drugs = ["INH", "MXF"] if args.drug == "both" else [args.drug]
    for drug in drugs:
        run_drug(drug, args)


if __name__ == "__main__":
    main()
