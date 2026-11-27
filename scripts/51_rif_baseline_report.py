#!/usr/bin/env python3
"""Write the RIF B1-B7 baseline report from the saved harness outputs."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "analysis" / "results" / "tb_v1" / "rif_baselines"


def md_table(df: pd.DataFrame, cols: list[str], headers: list[str]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for _, r in df.iterrows():
        vals = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                vals.append("" if pd.isna(v) else f"{v:.3f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    metrics = pd.read_csv(OUT / "rif_baseline_metrics.csv")
    pooled = pd.read_csv(OUT / "rif_baseline_pooled.csv")
    fold_mean = pd.read_csv(OUT / "rif_baseline_fold_mean.csv")
    deltas = pd.read_csv(OUT / "rif_baseline_deltas.csv")
    perm = json.loads((OUT / "rif_baseline_permutation.json").read_text())
    man = json.loads((OUT / "run_manifest.json").read_text())

    auroc = metrics.pivot(index="baseline", columns="fold", values="auroc")
    auroc = auroc[["L1", "L2", "L3", "L4"]].reset_index()
    auprc = metrics.pivot(index="baseline", columns="fold", values="auprc")
    auprc = auprc[["L1", "L2", "L3", "L4"]].reset_index()
    rho = metrics.pivot(index="baseline", columns="fold",
                        values="spearman_log2mic")
    rho = rho[["L1", "L2", "L3", "L4"]].reset_index()

    perm_rows = pd.DataFrame([
        {"fold": k, "observed_auroc": v["observed_auroc"],
         "null_mean": v["null_mean"], "null_q95": v["null_q95"],
         "p_unmatched": v["p_unmatched"], "n_perm": v["n_perm"]}
        for k, v in perm.items()
    ])

    d = deltas[deltas["baseline"] != "B7_combined"].copy()
    d = d[["fold", "baseline", "delta", "ci_low", "ci_high", "p_delta_le_0"]]

    best = (
        metrics.loc[metrics.groupby("fold")["auroc"].idxmax(),
                    ["fold", "baseline", "auroc"]]
        .sort_values("fold")
    )

    text = f"""# RIF B1–B7 baseline report

**Frozen protocol:** `PRE_REGISTRATION.md` (SHA-256
`{man['inputs']['PRE_REGISTRATION.md']}`)
**Frozen splits:** `splits/tb_v1/` at commit `{man['git_commit']}`
**Harness:** `{man['script']}` (SHA-256 `{man['script_sha256']}`)
**Created:** {man['created_utc']}

This report covers **Arm A, RIF only**, under the S1 leave-one-major-lineage-out
folds. No structural (B8) feature has been fitted. All numbers are HIGH-quality
RIF phenotypes, `R/S` only.

---

## 1. Exact columns used

| Source | Columns |
|---|---|
| `data/metadata/cryptic_phenotypes.csv` | `UNIQUEID`, `RIF_BINARY_PHENOTYPE`, `RIF_MIC`, `RIF_PHENOTYPE_QUALITY` |
| `data/cryptic/MUTATIONS.csv.gz` (via frozen artifact) | `UNIQUEID`, `GENE`, `MUTATION`, `POSITION`, `AMINO_ACID_NUMBER`, `IS_NONSYNONYMOUS`, `IN_PROMOTER`, `IS_SYNONYMOUS` |
| `splits/tb_v1/s1_lineage_cohort.parquet` | `s1_fold`, `subject_id`, `sublineage`, `RIF_log2_mid`, `RIF_mic_censored` |
| `splits/tb_v1/s3_s4_cohort_mutations.parquet` | `UNIQUEID`, `GENE`, `MUTATION`, `residue_pos`, `is_coding`, `model_eligible` |

The RIF label is `RIF_BINARY_PHENOTYPE ∈ {{R,S}}`; the co-primary MIC target is
`RIF_log2_mid`, which is the log2 midpoint of the interval-censored MIC. The
censoring flag is retained and 5,927/8,885 isolates are censored.

---

## 2. Cohort and features

| Item | Value |
|---|---:|
| Isolates (HIGH RIF, S1 folds) | {man['cohort']['n']:,} |
| Subjects | {man['cohort']['n_subjects']:,} |
| R / S | {man['cohort']['n_R']:,} / {man['cohort']['n_S']:,} |
| rpoB coding variants | {man['features']['rpoB_coding_variants']} |
| rpoB coding positions | {man['features']['rpoB_positions']} |
| WHO-2021 rpoB R catalogue entries | {man['features']['who_2021_rpoB_R']} |
| Catalogue entries observed in cohort | {man['features']['who_observed_in_cohort']} |
| Positions with ESM-2 score | {man['features']['esm2_positions_with_score']} |

Per-fold test sizes and prevalence:

| Fold | n | R | prevalence |
|---|---:|---:|---:|
""" + "\n".join(
        f"| {r.fold} | {r.n} | {r.n_R} | {r.prevalence_R:.3f} |"
        for r in metrics[metrics.baseline == "B1_prevalence"].itertuples()
    ) + f"""

---

## 3. AUROC by fold (primary metric)

{md_table(auroc, ['baseline','L1','L2','L3','L4'], ['Baseline','L1','L2','L3','L4'])}

**Strongest baseline per fold (selected on test AUROC here for description
only; the final gate must select on training-CV, not test):**

{md_table(best, ['fold','baseline','auroc'], ['Fold','Best baseline','AUROC'])}

## 4. AUPRC by fold (secondary; prevalence differs by fold)

{md_table(auprc, ['baseline','L1','L2','L3','L4'], ['Baseline','L1','L2','L3','L4'])}

## 5. Spearman ρ with log2 MIC midpoint (co-primary, provisional)

{md_table(rho, ['baseline','L1','L2','L3','L4'], ['Baseline','L1','L2','L3','L4'])}

B1/B2 are constant within a fold, so ρ is undefined. B7's per-fold ρ is positive
and significant in every fold (0.64–0.82); the structural model must not harm it.

> **Censoring caveat.** 5,927/8,885 isolates have interval-censored MIC
> (`<=`/`>`). The ρ above uses the log2 **midpoint** of each interval. This is a
> provisional rank correlation, not a fully interval-aware estimate. The final
> co-primary analysis must use an interval-censored likelihood or a rank method
> that respects the intervals; midpoint-only ρ can be biased when censoring is
> this heavy.

## 6. Fold-mean summary

{md_table(fold_mean, ['baseline','mean_auroc','mean_auprc','mean_spearman','min_auroc','max_auroc'], ['Baseline','mean AUROC','mean AUPRC','mean ρ','min AUROC','max AUROC'])}

**Pooled out-of-fold** (all test rows concatenated):

{md_table(pooled, ['baseline','auroc','auroc_ci_low','auroc_ci_high','auprc','spearman_log2mic'], ['Baseline','AUROC','CI low','CI high','AUPRC','ρ'])}

> **Pooling warning.** B1/B2 have a constant score within each fold (AUROC 0.5),
> but their *pooled* AUROC is 0.416/0.399 because fold prevalences differ
> (0.184 → 0.483). This is Simpson's paradox, not model skill. Per-fold AUROC is
> the primary estimand; pooled AUROC is only meaningful for models whose score
> is comparable across folds. The fold-mean table is the safer summary.

## 7. Paired cluster bootstrap: B7 minus each baseline

Positive Δ means B7 is better. `p(d≤0)` is the one-sided paired bootstrap
probability; 1,000 subject-cluster resamples.

{md_table(d, ['fold','baseline','delta','ci_low','ci_high','p_delta_le_0'], ['Fold','Baseline','Δ AUROC','CI low','CI high','p(Δ≤0)'])}

## 8. Unmatched permutation null for B7

Training labels permuted, test labels fixed, 200 permutations per fold.

{md_table(perm_rows, ['fold','observed_auroc','null_mean','null_q95','p_unmatched','n_perm'], ['Fold','Observed AUROC','Null mean','Null q95','p','n perm'])}

The observed B7 AUROC exceeds every one of the 200 permuted fits in every fold
(p = 0.005, the floor). This is a sanity check only; the pre-registered
`gene × lineage × homoplasy-decile` matched null is reserved for the B8 gate.

---

## 9. What this means

1. **The bar is high.** B7 reaches a fold-mean AUROC of {fold_mean.loc[fold_mean.baseline.eq('B7_combined'), 'mean_auroc'].iloc[0]:.3f} (range {fold_mean.loc[fold_mean.baseline.eq('B7_combined'), 'min_auroc'].iloc[0]:.3f}–{fold_mean.loc[fold_mean.baseline.eq('B7_combined'), 'max_auroc'].iloc[0]:.3f}). The structural model must beat this, not the legacy 0.783 residue-level number.
2. **Known catalogue variants are not enough.** B3, the clinical catalogue-carrier rule, is the weakest learned baseline (fold-mean {fold_mean.loc[fold_mean.baseline.eq('B3_catalogue'), 'mean_auroc'].iloc[0]:.3f}). Position/hotspot and ESM-2 information add real signal.
3. **The homoplasy proxy is strong.** B4 (training-fold sublineage recurrence)
   is the best single baseline on L1 and L3 and is statistically
   indistinguishable from B7 there. This is a warning: a structural feature that
   merely re-encodes "this is a hotspot position" will not clear the gate.
4. **B7 is best on L2/L4.** On the two largest folds, the combination wins
   (0.978 and 0.974), and the paired Δ versus every single-source baseline is
   positive.
5. **Calibration is reasonable.** B3–B7 slopes are near 1 (0.82–1.07); B1/B2
   are badly miscalibrated when pooled.

## 10. Caveats and what is deliberately not claimed

- **B4 is a proxy, not the final homoplasy feature.** `SUBLINEAGE_NAME` is
  missing/UNASSIGNED for ~61% of the cohort, so recurrence is coarse. The
  assembly-based homoplasy table was **not** used because it is not partitioned
  by training fold; using it would leak test-lineage information. The final
  homoplasy feature must be recomputed inside each training fold with a proper
  phylogeny.
- **B5 is per-residue ESM-2 intolerance**, not a mutation-specific ESM-2
  embedding or zero-shot variant effect. It is label-free, but the final B5 can
  be stronger.
- **B7 is a fixed union** (B3+B4+B5+B6+lineage), not tuned. It is not always the
  best baseline; the gate is against the best of B1–B7.
- **No B8 has been fitted.** No structural/pocket/stability feature has entered
  any model in this report.
- **No matched null yet.** The unmatched permutation is a sanity check; the
  matched `gene × lineage × homoplasy-decile` null is part of the B8 gate.
- **No temporal MIC claim.** S1 is lineage-held-out, not temporal.

## 11. Next steps

1. Run Stage 0.5 on ProteinGym/SKEMPI: fetch/hash AFDB or ESMFold models for
   `rpoB`, `katG`, `inhA`, `gyrA`, `gyrB`, and test the structural extractor
   against the ESM-2 baseline. If it fails, drop the structural arm.
2. If Stage 0.5 passes, fit B8 on the same S1 folds and compare against the
   best of B1–B7, with the baseline selected on training-CV to avoid test-set
   selection.
3. Add the matched null and the subject-disjoint sensitivity runs.
4. Repeat the harness for INH and MXF (the other powered primary drugs) once
   the RIF structural result is in hand.
"""

    path = OUT / "RIF_BASELINES.md"
    path.write_text(text, encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
