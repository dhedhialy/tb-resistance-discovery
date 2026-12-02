#!/usr/bin/env python3
"""Interval-censored MIC statistics and matched null for the frozen B7 scores.

For each drug (RIF, INH, MXF) on the frozen S1 folds, HIGH phenotypes:

  midpoint Spearman rho      the provisional estimate, for comparison only
  censored concordance (C)   rank agreement using the MIC intervals: a pair is
                             comparable only when one isolate's upper bound is
                             below the other's lower bound; C = concordant /
                             comparable (score ties count 0.5)
  interval-censored model    log2 MIC* = alpha_fold + beta * score + N(0, s^2),
                             fitted by maximum likelihood with each isolate's
                             [lower, upper] interval. Reported: beta, its
                             subject-bootstrap CI, and the likelihood-ratio
                             p-value against beta = 0.
  matched null               scores permuted within strata of
                             lineage x mutation-count decile; C and beta
                             recomputed. p = (1 + #{null >= obs}) / (1 + n).

Power rule: a fold with < 50 R or < 50 S is flagged report-only.

Usage:
  python3 scripts/97_censored_mic_matched_null.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, spearmanr

BASE = Path(__file__).resolve().parents[1]
SPLITS = BASE / "splits" / "tb_v1"
OUT = BASE / "analysis" / "results" / "censored_stats"
FOLDS = ["L1", "L2", "L3", "L4"]
DRUGS = {"RIF": ["rpoB"], "INH": ["katG", "inhA"], "MXF": ["gyrA", "gyrB"]}
N_PERM = 200
N_BOOT = 500
SEED = 42


def log2(x):
    return np.log2(np.clip(x, 1e-6, None))


def censored_cindex(score, lo, hi) -> tuple[float, int]:
    n = len(score)
    conc = comp = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            if hi[i] <= lo[j]:
                comp += 1
                conc += 1.0 if score[i] < score[j] else (
                    0.5 if score[i] == score[j] else 0.0)
            elif hi[j] <= lo[i]:
                comp += 1
                conc += 1.0 if score[j] < score[i] else (
                    0.5 if score[i] == score[j] else 0.0)
    return (conc / comp if comp else np.nan), comp


def nll(params, score, lo, hi, fold_codes, n_folds):
    alpha = params[:n_folds]
    beta, log_s = params[n_folds], params[n_folds + 1]
    sigma = np.exp(log_s)
    mu = alpha[fold_codes] + beta * score
    a = np.clip((lo - mu) / sigma, -40, 40)
    b = np.clip((hi - mu) / sigma, -40, 40)
    p = norm.cdf(b) - norm.cdf(a)
    return -np.sum(np.log(np.clip(p, 1e-12, None)))


def fit_model(score, lo, hi, fold_codes, n_folds, beta0=0.0):
    x0 = np.zeros(n_folds + 2)
    x0[:n_folds] = np.median((lo + hi) / 2)
    x0[n_folds] = beta0
    x0[n_folds + 1] = np.log(1.0)
    res = minimize(nll, x0, args=(score, lo, hi, fold_codes, n_folds),
                   method="L-BFGS-B")
    return res


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    muts = pd.read_parquet(
        SPLITS / "s3_s4_cohort_mutations.parquet",
        columns=["UNIQUEID", "GENE", "model_eligible"])
    rows, null_rows = [], []
    for drug, genes in DRUGS.items():
        c = pd.read_parquet(
            SPLITS / "s1_lineage_cohort.parquet",
            columns=["UNIQUEID", "subject_id", "s1_fold", "lineage",
                     f"{drug}_BINARY_PHENOTYPE", f"{drug}_PHENOTYPE_QUALITY",
                     f"{drug}_mic_lower", f"{drug}_mic_upper",
                     f"{drug}_log2_mid"])
        c = c[c[f"{drug}_PHENOTYPE_QUALITY"].eq("HIGH")
              & c[f"{drug}_BINARY_PHENOTYPE"].isin(["R", "S"])
              & c["s1_fold"].isin(FOLDS)].reset_index(drop=True)
        pred = pd.read_parquet(
            BASE / "analysis" / "results" / "tb_v1"
            / f"{drug.lower()}_baselines" / f"{drug.lower()}_baseline_predictions.parquet"
            if drug != "RIF" else
            BASE / "analysis" / "results" / "tb_v1" / "rif_baselines"
            / "rif_baseline_predictions.parquet",
            columns=["UNIQUEID", "baseline", "score"])
        pred = pred[pred["baseline"].eq("B7_combined")].drop_duplicates("UNIQUEID")
        c = c.merge(pred[["UNIQUEID", "score"]], on="UNIQUEID", how="inner")
        c = c[np.isfinite(c["score"])].reset_index(drop=True)
        power = {}
        for fold in FOLDS:
            d = c[c["s1_fold"] == fold]
            nr = int((d[f"{drug}_BINARY_PHENOTYPE"] == "R").sum())
            ns = int((d[f"{drug}_BINARY_PHENOTYPE"] == "S").sum())
            power[fold] = {"n_R": nr, "n_S": ns,
                           "powered": bool(nr >= 50 and ns >= 50)}
        powered = [f for f in FOLDS if power[f]["powered"]]
        # Power rule: report-only folds are excluded from the primary estimate.
        c = c[c["s1_fold"].isin(powered)].reset_index(drop=True)
        lo = log2(c[f"{drug}_mic_lower"].values)
        hi = log2(c[f"{drug}_mic_upper"].values)
        score = c["score"].values
        mid = pd.to_numeric(c[f"{drug}_log2_mid"], errors="coerce").values
        fold_codes = pd.Categorical(c["s1_fold"], categories=FOLDS).codes
        subj = pd.Categorical(c["subject_id"]).codes

        # mutation count per isolate for matching strata
        mm = muts[muts["GENE"].isin(genes) & muts["model_eligible"]
                  & muts["UNIQUEID"].isin(set(c["UNIQUEID"]))]
        cnt = mm.groupby("UNIQUEID").size()
        n_mut = c["UNIQUEID"].map(cnt).fillna(0).values
        strata = (
            c["lineage"].astype(str) + "|"
            + pd.qcut(pd.Series(n_mut).rank(method="first"), 10,
                      labels=False, duplicates="drop").astype(str).values
        )

        rho = spearmanr(score, mid).correlation
        C, n_pairs = censored_cindex(score, lo, hi)
        fit = fit_model(score, lo, hi, fold_codes, len(FOLDS))
        alpha = fit.x[:len(FOLDS)]
        beta = fit.x[len(FOLDS)]
        fit0 = fit_model(score, lo, hi, fold_codes, len(FOLDS))
        # beta = 0 restricted fit
        def nll0(p):
            return nll(np.r_[p[:len(FOLDS)], 0.0, p[len(FOLDS)]],
                       score, lo, hi, fold_codes, len(FOLDS))
        x0 = np.r_[fit0.x[:len(FOLDS)], fit0.x[len(FOLDS) + 1]]
        r0 = minimize(nll0, x0, method="L-BFGS-B")
        lr = 2 * (r0.fun - fit.fun)
        from scipy.stats import chi2
        p_lr = float(chi2.sf(max(lr, 0), 1))

        # subject bootstrap
        boots = []
        subjects = np.unique(subj)
        for _ in range(N_BOOT):
            pick = rng.choice(subjects, size=len(subjects), replace=True)
            idx = np.concatenate([np.where(subj == s)[0] for s in pick])
            if len(np.unique(fold_codes[idx])) < 2:
                continue
            b = fit_model(score[idx], lo[idx], hi[idx],
                          fold_codes[idx], len(FOLDS))
            boots.append(b.x[len(FOLDS)])
        b_lo, b_hi = np.percentile(boots, [2.5, 97.5])

        # matched null
        null_C, null_b = [], []
        for _ in range(N_PERM):
            perm = score.copy()
            for s in np.unique(strata):
                idx = np.where(strata == s)[0]
                perm[idx] = rng.permutation(perm[idx])
            nC, _ = censored_cindex(perm, lo, hi)
            nb = fit_model(perm, lo, hi, fold_codes, len(FOLDS)).x[len(FOLDS)]
            null_C.append(nC)
            null_b.append(nb)
        null_C, null_b = np.array(null_C), np.array(null_b)
        p_C = float((1 + np.sum(null_C >= C)) / (1 + len(null_C)))
        p_b = float((1 + np.sum(null_b >= beta)) / (1 + len(null_b)))

        rows.append({
            "drug": drug, "n": len(c), "subjects": int(c["subject_id"].nunique()),
            "spearman_midpoint": float(rho),
            "censored_cindex": float(C), "comparable_pairs": int(n_pairs),
            "beta": float(beta), "beta_ci_low": float(b_lo),
            "beta_ci_high": float(b_hi), "lr_p": p_lr,
            "matched_null_C_mean": float(null_C.mean()),
            "matched_null_beta_mean": float(null_b.mean()),
            "p_matched_C": p_C, "p_matched_beta": p_b,
            "powered_folds": [f for f in FOLDS if power[f]["powered"]],
            "report_only_folds": [f for f in FOLDS if not power[f]["powered"]],
        })
        null_rows.append({"drug": drug, "null_C": null_C.tolist(),
                          "null_beta": null_b.tolist()})
        print(f"\n=== {drug} (n={len(c)}) ===")
        print(f"  midpoint rho {rho:.3f} | censored C {C:.3f} "
              f"({n_pairs:,} comparable pairs)")
        print(f"  beta {beta:+.4f} [{b_lo:+.4f},{b_hi:+.4f}] LR p={p_lr:.4g}")
        print(f"  matched null: C mean {null_C.mean():.3f} p={p_C:.4f}; "
              f"beta mean {null_b.mean():+.4f} p={p_b:.4f}")
        print(f"  powered {[f for f in FOLDS if power[f]['powered']]} | "
              f"report-only {[f for f in FOLDS if not power[f]['powered']]}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "censored_stats.csv", index=False)
    (OUT / "matched_null.json").write_text(
        json.dumps(null_rows, indent=2), encoding="utf-8")
    print(f"\nWrote {OUT / 'censored_stats.csv'}")
    return 0


if __name__ == "__main__":
    main()
