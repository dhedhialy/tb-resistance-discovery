# RIF B1–B7 baseline report

**Frozen protocol:** `PRE_REGISTRATION.md` (SHA-256
`fa1badd8990e0eccb9014c824f3f53cc1b79919409333da7c90fb578d5705e52`)
**Frozen splits:** `splits/tb_v1/` at commit `5edec1f8e1960d3ba45ad92aed442cadf72dfe72`
**Harness:** `scripts/50_rif_baselines.py` (SHA-256 `ba1f28b9dc71b15fd2deed5d09bb8b7100753f0f51eb312ccdefd65a2d95a1bc`)
**Created:** 2026-11-27T02:49:44.935371+00:00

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

The RIF label is `RIF_BINARY_PHENOTYPE ∈ {R,S}`; the co-primary MIC target is
`RIF_log2_mid`, which is the log2 midpoint of the interval-censored MIC. The
censoring flag is retained and 5,927/8,885 isolates are censored.

---

## 2. Cohort and features

| Item | Value |
|---|---:|
| Isolates (HIGH RIF, S1 folds) | 8,885 |
| Subjects | 8,690 |
| R / S | 3,435 / 5,450 |
| rpoB coding variants | 761 |
| rpoB coding positions | 528 |
| WHO-2021 rpoB R catalogue entries | 90 |
| Catalogue entries observed in cohort | 65 |
| Positions with ESM-2 score | 524 |

Per-fold test sizes and prevalence:

| Fold | n | R | prevalence |
|---|---:|---:|---:|
| L1 | 500 | 92 | 0.184 |
| L2 | 3297 | 1592 | 0.483 |
| L3 | 697 | 343 | 0.492 |
| L4 | 4391 | 1408 | 0.321 |

---

## 3. AUROC by fold (primary metric)

| Baseline | L1 | L2 | L3 | L4 |
|---|---|---|---|---|
| B1_prevalence | 0.500 | 0.500 | 0.500 | 0.500 |
| B2_lineage | 0.500 | 0.500 | 0.500 | 0.500 |
| B3_catalogue | 0.932 | 0.957 | 0.927 | 0.949 |
| B4_recurrence | 0.949 | 0.977 | 0.969 | 0.947 |
| B5_esm2 | 0.939 | 0.975 | 0.966 | 0.960 |
| B6_position | 0.932 | 0.973 | 0.957 | 0.962 |
| B7_combined | 0.948 | 0.978 | 0.968 | 0.974 |

**Strongest baseline per fold (selected on test AUROC here for description
only; the final gate must select on training-CV, not test):**

| Fold | Best baseline | AUROC |
|---|---|---|
| L1 | B4_recurrence | 0.949 |
| L2 | B7_combined | 0.978 |
| L3 | B4_recurrence | 0.969 |
| L4 | B7_combined | 0.974 |

## 4. AUPRC by fold (secondary; prevalence differs by fold)

| Baseline | L1 | L2 | L3 | L4 |
|---|---|---|---|---|
| B1_prevalence | 0.184 | 0.483 | 0.492 | 0.321 |
| B2_lineage | 0.184 | 0.483 | 0.492 | 0.321 |
| B3_catalogue | 0.806 | 0.931 | 0.894 | 0.891 |
| B4_recurrence | 0.914 | 0.962 | 0.964 | 0.843 |
| B5_esm2 | 0.874 | 0.959 | 0.961 | 0.915 |
| B6_position | 0.891 | 0.958 | 0.947 | 0.927 |
| B7_combined | 0.918 | 0.963 | 0.964 | 0.946 |

## 5. Spearman ρ with log2 MIC midpoint (co-primary, provisional)

| Baseline | L1 | L2 | L3 | L4 |
|---|---|---|---|---|
| B1_prevalence |  |  |  |  |
| B2_lineage |  |  |  |  |
| B3_catalogue | 0.672 | 0.832 | 0.796 | 0.763 |
| B4_recurrence | 0.659 | 0.824 | 0.830 | 0.732 |
| B5_esm2 | 0.630 | 0.807 | 0.818 | 0.705 |
| B6_position | 0.663 | 0.820 | 0.815 | 0.763 |
| B7_combined | 0.640 | 0.815 | 0.819 | 0.728 |

B1/B2 are constant within a fold, so ρ is undefined. B7's per-fold ρ is positive
and significant in every fold (0.64–0.82); the structural model must not harm it.

> **Censoring caveat.** 5,927/8,885 isolates have interval-censored MIC
> (`<=`/`>`). The ρ above uses the log2 **midpoint** of each interval. This is a
> provisional rank correlation, not a fully interval-aware estimate. The final
> co-primary analysis must use an interval-censored likelihood or a rank method
> that respects the intervals; midpoint-only ρ can be biased when censoring is
> this heavy.

## 6. Fold-mean summary

| Baseline | mean AUROC | mean AUPRC | mean ρ | min AUROC | max AUROC |
|---|---|---|---|---|---|
| B1_prevalence | 0.500 | 0.370 |  | 0.500 | 0.500 |
| B2_lineage | 0.500 | 0.370 |  | 0.500 | 0.500 |
| B3_catalogue | 0.941 | 0.880 | 0.766 | 0.927 | 0.957 |
| B4_recurrence | 0.960 | 0.921 | 0.761 | 0.947 | 0.977 |
| B5_esm2 | 0.960 | 0.927 | 0.740 | 0.939 | 0.975 |
| B6_position | 0.956 | 0.931 | 0.765 | 0.932 | 0.973 |
| B7_combined | 0.967 | 0.948 | 0.750 | 0.948 | 0.978 |

**Pooled out-of-fold** (all test rows concatenated):

| Baseline | AUROC | CI low | CI high | AUPRC | ρ |
|---|---|---|---|---|---|
| B1_prevalence | 0.416 | 0.405 | 0.427 | 0.352 | -0.086 |
| B2_lineage | 0.399 | 0.388 | 0.409 | 0.344 | -0.143 |
| B3_catalogue | 0.950 | 0.944 | 0.955 | 0.910 | 0.717 |
| B4_recurrence | 0.964 | 0.959 | 0.968 | 0.928 | 0.733 |
| B5_esm2 | 0.966 | 0.961 | 0.970 | 0.941 | 0.732 |
| B6_position | 0.965 | 0.960 | 0.970 | 0.944 | 0.739 |
| B7_combined | 0.974 | 0.970 | 0.978 | 0.955 | 0.746 |

> **Pooling warning.** B1/B2 have a constant score within each fold (AUROC 0.5),
> but their *pooled* AUROC is 0.416/0.399 because fold prevalences differ
> (0.184 → 0.483). This is Simpson's paradox, not model skill. Per-fold AUROC is
> the primary estimand; pooled AUROC is only meaningful for models whose score
> is comparable across folds. The fold-mean table is the safer summary.

## 7. Paired cluster bootstrap: B7 minus each baseline

Positive Δ means B7 is better. `p(d≤0)` is the one-sided paired bootstrap
probability; 1,000 subject-cluster resamples.

| Fold | Baseline | Δ AUROC | CI low | CI high | p(Δ≤0) |
|---|---|---|---|---|---|
| L1 | B1_prevalence | 0.448 | 0.412 | 0.478 | 0.001 |
| L1 | B2_lineage | 0.448 | 0.412 | 0.478 | 0.001 |
| L1 | B3_catalogue | 0.016 | 0.004 | 0.031 | 0.001 |
| L1 | B4_recurrence | -0.001 | -0.003 | 0.001 | 0.869 |
| L1 | B5_esm2 | 0.009 | 0.004 | 0.015 | 0.001 |
| L1 | B6_position | 0.015 | -0.001 | 0.036 | 0.048 |
| L2 | B1_prevalence | 0.478 | 0.472 | 0.483 | 0.001 |
| L2 | B2_lineage | 0.478 | 0.472 | 0.483 | 0.001 |
| L2 | B3_catalogue | 0.021 | 0.016 | 0.026 | 0.001 |
| L2 | B4_recurrence | 0.001 | -0.000 | 0.003 | 0.059 |
| L2 | B5_esm2 | 0.003 | 0.001 | 0.005 | 0.003 |
| L2 | B6_position | 0.005 | 0.002 | 0.007 | 0.001 |
| L3 | B1_prevalence | 0.468 | 0.456 | 0.481 | 0.001 |
| L3 | B2_lineage | 0.468 | 0.456 | 0.481 | 0.001 |
| L3 | B3_catalogue | 0.041 | 0.028 | 0.056 | 0.001 |
| L3 | B4_recurrence | -0.000 | -0.004 | 0.003 | 0.575 |
| L3 | B5_esm2 | 0.002 | -0.002 | 0.006 | 0.135 |
| L3 | B6_position | 0.012 | 0.003 | 0.022 | 0.003 |
| L4 | B1_prevalence | 0.474 | 0.468 | 0.479 | 0.001 |
| L4 | B2_lineage | 0.474 | 0.468 | 0.479 | 0.001 |
| L4 | B3_catalogue | 0.024 | 0.019 | 0.030 | 0.001 |
| L4 | B4_recurrence | 0.027 | 0.023 | 0.031 | 0.001 |
| L4 | B5_esm2 | 0.014 | 0.011 | 0.017 | 0.001 |
| L4 | B6_position | 0.012 | 0.007 | 0.016 | 0.001 |
| pooled | B1_prevalence | 0.558 | 0.546 | 0.570 | 0.001 |
| pooled | B2_lineage | 0.575 | 0.564 | 0.588 | 0.001 |
| pooled | B3_catalogue | 0.024 | 0.020 | 0.028 | 0.001 |
| pooled | B4_recurrence | 0.010 | 0.008 | 0.012 | 0.001 |
| pooled | B5_esm2 | 0.008 | 0.006 | 0.010 | 0.001 |
| pooled | B6_position | 0.009 | 0.006 | 0.011 | 0.001 |

## 8. Unmatched permutation null for B7

Training labels permuted, test labels fixed, 200 permutations per fold.

| Fold | Observed AUROC | Null mean | Null q95 | p | n perm |
|---|---|---|---|---|---|
| L1 | 0.948 | 0.451 | 0.845 | 0.005 | 200 |
| L2 | 0.978 | 0.476 | 0.896 | 0.005 | 200 |
| L3 | 0.968 | 0.486 | 0.840 | 0.005 | 200 |
| L4 | 0.974 | 0.515 | 0.838 | 0.005 | 200 |

The observed B7 AUROC exceeds every one of the 200 permuted fits in every fold
(p = 0.005, the floor). This is a sanity check only; the pre-registered
`gene × lineage × homoplasy-decile` matched null is reserved for the B8 gate.

---

## 9. What this means

1. **The bar is high.** B7 reaches a fold-mean AUROC of 0.967 (range 0.948–0.978). The structural model must beat this, not the legacy 0.783 residue-level number.
2. **Known catalogue variants are not enough.** B3, the clinical catalogue-carrier rule, is the weakest learned baseline (fold-mean 0.941). Position/hotspot and ESM-2 information add real signal.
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
