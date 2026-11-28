# MXF B1–B7 baseline report

**Frozen protocol:** `PRE_REGISTRATION.md` (SHA-256 `fa1badd8990e0eccb9014c824f3f53cc1b79919409333da7c90fb578d5705e52`)  
**Extension amendment:** `INH_MXF_AMENDMENT.md` (SHA-256 `9bcc5ac69f796f36d3b99f63ec043c6996ef84fca7ba1f3ee4106de60fdeb6bc`)  
**Frozen splits:** `splits/tb_v1/` at commit `5edec1f8e1960d3ba45ad92aed442cadf72dfe72`  
**Harness:** `scripts/52_inh_mxf_baselines.py` (SHA-256 `b5af8e5dc954a3035d5926558055602071c858728815c47a926c27e94fb71d71`)  
**Report generator:** `scripts/53_inh_mxf_report.py` (SHA-256 `1c68d30a268fc2d98aca5166d86efb39fe3134db409158b1640e5b698ad2eb5e`)  
**Created:** 2026-11-28T04:20:25.431287+00:00

This report covers **Arm A, MXF only**, genes **gyrA, gyrB**, under the S1 leave-one-major-lineage-out folds. No structural (B8) feature has been fitted. All numbers are HIGH-quality MXF phenotypes, `R/S` only.

---

## 1. Exact columns used

| Source | Columns |
|---|---|
| `splits/tb_v1/s1_lineage_cohort.parquet` | `MXF_BINARY_PHENOTYPE`, `MXF_MIC`, `MXF_PHENOTYPE_QUALITY`, `MXF_log2_mid`, `MXF_mic_censored`, `s1_fold`, `subject_id`, `sublineage` |
| `splits/tb_v1/s3_s4_cohort_mutations.parquet` | `UNIQUEID`, `GENE`, `MUTATION`, `POSITION`, `residue_pos`, `is_coding`, `is_promoter`, `model_eligible` |
| `data/who/who_2021_mutations.csv` | `gene`, `mutation`, `residue_pos`, `pred`, `drug` |
| `analysis/results/hotspot_model/residue_hotspot_data.csv` | `gene`, `residue_pos`, `esm2_intolerance` |

The label is `MXF_BINARY_PHENOTYPE ∈ {R,S}`; the co-primary MIC target is `MXF_log2_mid`. 1186/6740 isolates have interval-censored MIC (`<=`/`>`); the midpoint ρ is provisional.

---

## 2. Cohort and features

| Item | Value |
|---|---:|
| Isolates (HIGH MXF, S1 folds) | 6,740 |
| Subjects | 6,661 |
| R / S | 991 / 5,749 |
| Variants after lineage-marker exclusion | 889 |
| Feature positions (gene × residue/promoter) | 710 |
| WHO-2021 MXF R catalogue entries | 14 |
| Catalogue entries observed in cohort | 12 |
| Positions with ESM-2 score | 653 |
| Promoter positions | 57 |
| Lineage-marker rows excluded | 19,495 |

Per-fold test sizes, prevalence, and power:

| Fold | n | R | S | prevalence | powered | B4 |
|---|---:|---:|---:|---:|---|---|
| L1 | 384 | 18 | 366 | 0.047 | no † | defined |
| L2 | 2,465 | 638 | 1,827 | 0.259 | yes | defined |
| L3 | 547 | 44 | 503 | 0.080 | no † | defined |
| L4 | 3,344 | 291 | 3,053 | 0.087 | yes | undefined |

† Report-only: L1, L3 fail the pre-registered power rule (≥50 R and ≥50 S). They are shown but excluded from the powered-fold summaries and from any claim.

## 3. AUROC by fold (primary metric)

| Baseline | L1† | L2 | L3† | L4 |
|---|---|---|---|---|
| B1 prevalence | 0.500 | 0.500 | 0.500 | 0.500 |
| B2 lineage | 0.500 | 0.500 | 0.500 | 0.500 |
| B3 catalogue | 0.854 | 0.908 | 0.877 | 0.864 |
| B4 recurrence | 0.858 | 0.950 | 0.918 | undef |
| B5 ESM-2 | 0.508 | 0.948 | 0.923 | 0.847 |
| B6 position | 0.859 | 0.919 | 0.922 | 0.899 |
| B7 combined | 0.860 | 0.951 | 0.930 | 0.908 |

**Strongest baseline per fold (selected on test AUROC for description only; the final gate must select on training CV, not test):**

| Fold | Best baseline | AUROC |
|---|---|---|
| L1 † | B7 combined | 0.860 |
| L2 | B7 combined | 0.951 |
| L3 † | B7 combined | 0.930 |
| L4 | B7 combined | 0.908 |

## 4. AUPRC by fold (secondary; prevalence differs by fold)

| Baseline | L1† | L2 | L3† | L4 |
|---|---|---|---|---|
| B1 prevalence | 0.047 | 0.259 | 0.080 | 0.087 |
| B2 lineage | 0.047 | 0.259 | 0.080 | 0.087 |
| B3 catalogue | 0.535 | 0.752 | 0.364 | 0.646 |
| B4 recurrence | 0.683 | 0.835 | 0.531 | undef |
| B5 ESM-2 | 0.048 | 0.832 | 0.531 | 0.508 |
| B6 position | 0.683 | 0.800 | 0.531 | 0.705 |
| B7 combined | 0.683 | 0.842 | 0.569 | 0.738 |
| prevalence | 0.047 | 0.259 | 0.080 | 0.087 |

## 5. Spearman ρ with log2 MIC midpoint (co-primary, provisional)

| Baseline | L1† | L2 | L3† | L4 |
|---|---|---|---|---|
| B1 prevalence | — | — | — | — |
| B2 lineage | — | — | — | — |
| B3 catalogue | 0.338 | 0.687 | 0.633 | 0.408 |
| B4 recurrence | 0.327 | 0.711 | 0.647 | undef |
| B5 ESM-2 | 0.083 | 0.706 | 0.623 | 0.117 |
| B6 position | 0.308 | 0.687 | 0.654 | 0.420 |
| B7 combined | 0.309 | 0.711 | 0.636 | 0.147 |

B1/B2 are constant within a fold, so ρ is undefined. The midpoint ρ is not interval-aware; the final co-primary analysis needs an interval-censored method.

## 6. Fold-mean summary

Means below use **powered folds only** and skip undefined B4.

| Baseline | mean AUROC | mean AUPRC | mean ρ | min AUROC | max AUROC | folds |
|---|---|---|---|---|---|---:|
| B1 prevalence | 0.500 | 0.173 | — | 0.500 | 0.500 | 2 |
| B2 lineage | 0.500 | 0.173 | — | 0.500 | 0.500 | 2 |
| B3 catalogue | 0.886 | 0.699 | 0.547 | 0.864 | 0.908 | 2 |
| B4 recurrence | 0.950 | 0.835 | 0.711 | 0.950 | 0.950 | 1 |
| B5 ESM-2 | 0.898 | 0.670 | 0.411 | 0.847 | 0.948 | 2 |
| B6 position | 0.909 | 0.753 | 0.554 | 0.899 | 0.919 | 2 |
| B7 combined | 0.930 | 0.790 | 0.429 | 0.908 | 0.951 | 2 |

## 7. Pooled out-of-fold (secondary)

All test rows concatenated (B4 covers only its defined folds; see the note below). Pooled AUROC mixes fold prevalences and is not the primary estimand.

| Baseline | n | AUROC | CI low | CI high | AUPRC | ρ |
|---|---:|---|---|---|---|---|
| B1 prevalence | 6,740 | 0.342 | 0.324 | 0.359 | 0.125 | 0.021 |
| B2 lineage | 6,740 | 0.331 | 0.315 | 0.347 | 0.123 | -0.200 |
| B3 catalogue | 6,740 | 0.888 | 0.872 | 0.902 | 0.656 | 0.508 |
| B4 recurrence | 3,396 | 0.939 | 0.927 | 0.948 | 0.778 | 0.445 |
| B5 ESM-2 | 6,740 | 0.905 | 0.894 | 0.914 | 0.666 | 0.437 |
| B6 position | 6,740 | 0.901 | 0.887 | 0.916 | 0.727 | 0.511 |
| B7 combined | 6,740 | 0.940 | 0.930 | 0.950 | 0.779 | 0.257 |

**Powered-folds-only pooled sensitivity** (L2, L4):

| Baseline | n | AUROC | AUPRC | ρ |
|---|---:|---|---|---|
| B1 prevalence | 5,809 | 0.344 | 0.137 | -0.020 |
| B2 lineage | 5,809 | 0.344 | 0.137 | -0.020 |
| B3 catalogue | 5,809 | 0.893 | 0.725 | 0.508 |
| B4 recurrence | 2,465 | 0.950 | 0.835 | 0.711 |
| B5 ESM-2 | 5,809 | 0.907 | 0.705 | 0.458 |
| B6 position | 5,809 | 0.905 | 0.770 | 0.512 |
| B7 combined | 5,809 | 0.946 | 0.815 | 0.329 |

> In the all-fold pooled table, B4 covers L1, L2, L3; in the powered-only table it covers L2. It is undefined on L4 and is not comparable to B7 on all rows.

> **Pooling warning.** B1/B2 are constant within each fold (AUROC 0.5), but their pooled AUROC can depart from 0.5 when fold prevalences differ. That is Simpson's paradox, not skill.

## 8. Paired cluster bootstrap: B7 minus each baseline

Positive Δ means B7 is better. `p(Δ≤0)` is the one-sided paired bootstrap probability; 1,000 subject-cluster resamples. Undefined-B4 folds are omitted.

| Fold | Baseline | Δ AUROC | CI low | CI high | p(Δ≤0) |
|---|---|---|---|---|---|
| L1 † | B1 prevalence | +0.360 | +0.251 | +0.460 | 0.0010 |
| L1 † | B2 lineage | +0.360 | +0.251 | +0.460 | 0.0010 |
| L1 † | B3 catalogue | +0.005 | +0.001 | +0.010 | 0.0070 |
| L1 † | B4 recurrence | +0.002 | -0.001 | +0.006 | 0.0759 |
| L1 † | B5 ESM-2 | +0.351 | +0.242 | +0.449 | 0.0010 |
| L1 † | B6 position | +0.001 | -0.002 | +0.004 | 0.3297 |
| L2 | B1 prevalence | +0.451 | +0.442 | +0.460 | 0.0010 |
| L2 | B2 lineage | +0.451 | +0.442 | +0.460 | 0.0010 |
| L2 | B3 catalogue | +0.044 | +0.033 | +0.055 | 0.0010 |
| L2 | B4 recurrence | +0.002 | +0.000 | +0.004 | 0.0080 |
| L2 | B5 ESM-2 | +0.003 | +0.001 | +0.005 | 0.0010 |
| L2 | B6 position | +0.033 | +0.023 | +0.043 | 0.0010 |
| L3 † | B1 prevalence | +0.430 | +0.377 | +0.470 | 0.0010 |
| L3 † | B2 lineage | +0.430 | +0.377 | +0.470 | 0.0010 |
| L3 † | B3 catalogue | +0.053 | +0.019 | +0.091 | 0.0010 |
| L3 † | B4 recurrence | +0.012 | -0.001 | +0.036 | 0.0549 |
| L3 † | B5 ESM-2 | +0.007 | -0.000 | +0.017 | 0.0390 |
| L3 † | B6 position | +0.008 | -0.005 | +0.030 | 0.1938 |
| L4 | B1 prevalence | +0.408 | +0.382 | +0.431 | 0.0010 |
| L4 | B2 lineage | +0.408 | +0.382 | +0.431 | 0.0010 |
| L4 | B3 catalogue | +0.044 | +0.024 | +0.063 | 0.0010 |
| L4 | B5 ESM-2 | +0.061 | +0.043 | +0.078 | 0.0010 |
| L4 | B6 position | +0.010 | -0.008 | +0.026 | 0.1508 |
| pooled | B1 prevalence | +0.598 | +0.576 | +0.619 | 0.0010 |
| pooled | B2 lineage | +0.609 | +0.589 | +0.628 | 0.0010 |
| pooled | B3 catalogue | +0.052 | +0.039 | +0.066 | 0.0010 |
| pooled | B4 recurrence | +0.005 | +0.002 | +0.008 | 0.0010 |
| pooled | B5 ESM-2 | +0.035 | +0.028 | +0.043 | 0.0010 |
| pooled | B6 position | +0.039 | +0.025 | +0.053 | 0.0010 |

Pooled B4 comparisons use only L1, L2, L3; the other folds are excluded because B4 is undefined there.

## 9. Unmatched permutation null for B7

Training labels permuted, test labels fixed, 200 permutations per fold.

| Fold | Observed AUROC | Null mean | Null q95 | p | n perm |
|---|---|---|---|---|---:|
| L1 † | 0.860 | 0.487 | 0.858 | 0.0498 | 200 |
| L2 | 0.951 | 0.416 | 0.893 | 0.0050 | 200 |
| L3 † | 0.930 | 0.454 | 0.860 | 0.0050 | 200 |
| L4 | 0.908 | 0.489 | 0.773 | 0.0050 | 200 |

This is a sanity check only. The pre-registered `gene × lineage × homoplasy-decile` matched null is reserved for the B8 gate; no B8 is fitted here.

## 10. What this means

1. **B7 powered-fold mean AUROC is 0.930.** The strongest fully-covered single-source baseline is B6 position at 0.909 (Δ = +0.021); B3 (catalogue carrier) is 0.886.
2. **B4 availability and performance differ by drug.** Powered-fold means are B4 0.950 on L2 and B5 0.898 on L2, L4. B4 is undefined on L4 because the training folds have fewer than two assigned sublineages, so its mean is not directly comparable to B7's on the full powered set.
3. **B7 beats B3 with a CI excluding zero on 2/2 powered folds.** The catalogue rule is the clinical baseline the model must improve on.
4. **B7 adds little over B4 where B4 exists.** Mean paired Δ(B7−B4) = +0.002 across L2 (only L2 is available). The union's gains are mainly over B3 and B6, not over the strongest single-source feature.
5. **B7 mean ρ is 0.429, below the best fully-covered single-source mean ρ of 0.554 (B6 position); Δ = -0.125.** AUROC and ρ are co-primary and need not agree; an AUROC gain that lowers ρ is not a free win. On L4 (ρ=0.147, AUROC=0.908), B7's AUROC is high but its ρ is low; the classifier and the MIC ranker disagree there.
6. **Only L2, L4 are powered.** L1, L3 are report-only and must not be used to claim superiority; their CIs are wide and their prevalence is extreme.
7. **The permutation floor is p = 0.0050.** The unmatched null is a sanity check, not the B8 gate.

## 11. Caveats and what is deliberately not claimed

- **Lineage-marker exclusion.** `gyrA` E21Q, `gyrA` G668D, `gyrA` S95T, and `katG` R463L are near-universal lineage markers. They are removed from B4/B5/B6 because max-over-positions would otherwise collapse to a gene-level "any mutation" feature, which `PRE_REGISTRATION.md` bans. They remain in the raw table and are not features. **This exclusion was introduced after a smoke test and before the full run; it is a post-hoc design choice, disclosed in the amendment.**
- **Promoter variants.** Coding variants use the amino-acid residue; promoter/intergenic eligible variants use the nucleotide `POSITION`. The gene is part of every key. Promoter positions enter B4/B6 only: there are no WHO-2021 promoter R entries for these drugs, and B5 has no residue to score.
- **B4 is a coarse proxy.** It counts distinct training sublineages per position. It is undefined when the training folds contain fewer than two assigned sublineages (here: L4). In those folds B7 omits B4 rather than substituting an any-mutation feature. Because `SUBLINEAGE_NAME` is populated almost entirely in L4, B4 for the L1–L3 held-out folds is estimated from the L4 training sublineages; it is not a balanced pan-lineage homoplasy estimate.
- **B5 is per-residue ESM-2 intolerance**, not a mutation-specific embedding or a zero-shot variant-effect score. B4 and B5 are correlated by construction: both are max-over-carried-positions, and positions that recur across sublineages tend to be ESM-2-intolerant. Their similar fold means are not two independent signals.
- **Interval censoring.** 1186/6740 MICs are censored; ρ uses the log2 midpoint and is provisional.
- **No B8.** Stage 0.5 failed its frozen gate (`analysis/results/stage0_5/STAGE0_5_REPORT.md`), so no structural, pocket, or stability feature enters any model here.
- **No temporal claim.** S1 is lineage-held-out, not temporal.

