# INH B1–B7 baseline report

**Frozen protocol:** `PRE_REGISTRATION.md` (SHA-256 `fa1badd8990e0eccb9014c824f3f53cc1b79919409333da7c90fb578d5705e52`)  
**Extension amendment:** `INH_MXF_AMENDMENT.md` (SHA-256 `9bcc5ac69f796f36d3b99f63ec043c6996ef84fca7ba1f3ee4106de60fdeb6bc`)  
**Frozen splits:** `splits/tb_v1/` at commit `5edec1f8e1960d3ba45ad92aed442cadf72dfe72`  
**Harness:** `scripts/52_inh_mxf_baselines.py` (SHA-256 `b5af8e5dc954a3035d5926558055602071c858728815c47a926c27e94fb71d71`)  
**Report generator:** `scripts/53_inh_mxf_report.py` (SHA-256 `1c68d30a268fc2d98aca5166d86efb39fe3134db409158b1640e5b698ad2eb5e`)  
**Created:** 2026-11-28T04:18:01.651577+00:00

This report covers **Arm A, INH only**, genes **katG, inhA**, under the S1 leave-one-major-lineage-out folds. No structural (B8) feature has been fitted. All numbers are HIGH-quality INH phenotypes, `R/S` only.

---

## 1. Exact columns used

| Source | Columns |
|---|---|
| `splits/tb_v1/s1_lineage_cohort.parquet` | `INH_BINARY_PHENOTYPE`, `INH_MIC`, `INH_PHENOTYPE_QUALITY`, `INH_log2_mid`, `INH_mic_censored`, `s1_fold`, `subject_id`, `sublineage` |
| `splits/tb_v1/s3_s4_cohort_mutations.parquet` | `UNIQUEID`, `GENE`, `MUTATION`, `POSITION`, `residue_pos`, `is_coding`, `is_promoter`, `model_eligible` |
| `data/who/who_2021_mutations.csv` | `gene`, `mutation`, `residue_pos`, `pred`, `drug` |
| `analysis/results/hotspot_model/residue_hotspot_data.csv` | `gene`, `residue_pos`, `esm2_intolerance` |

The label is `INH_BINARY_PHENOTYPE ∈ {R,S}`; the co-primary MIC target is `INH_log2_mid`. 3653/9448 isolates have interval-censored MIC (`<=`/`>`); the midpoint ρ is provisional.

---

## 2. Cohort and features

| Item | Value |
|---|---:|
| Isolates (HIGH INH, S1 folds) | 9,448 |
| Subjects | 9,259 |
| R / S | 4,437 / 5,011 |
| Variants after lineage-marker exclusion | 1,007 |
| Feature positions (gene × residue/promoter) | 625 |
| WHO-2021 INH R catalogue entries | 3 |
| Catalogue entries observed in cohort | 3 |
| Positions with ESM-2 score | 602 |
| Promoter positions | 23 |
| Lineage-marker rows excluded | 4,597 |

> The frozen WHO-2021 INH R list contains only `katG` S315N, S315T, and W328L; it has no `inhA` promoter R entry. B3 is therefore a deliberately conservative catalogue baseline, not the full clinical INH catalogue.

Per-fold test sizes, prevalence, and power:

| Fold | n | R | S | prevalence | powered | B4 |
|---|---:|---:|---:|---:|---|---|
| L1 | 513 | 131 | 382 | 0.255 | yes | defined |
| L2 | 3,340 | 1,960 | 1,380 | 0.587 | yes | defined |
| L3 | 734 | 376 | 358 | 0.512 | yes | defined |
| L4 | 4,861 | 1,970 | 2,891 | 0.405 | yes | undefined |

## 3. AUROC by fold (primary metric)

| Baseline | L1 | L2 | L3 | L4 |
|---|---|---|---|---|
| B1 prevalence | 0.500 | 0.500 | 0.500 | 0.500 |
| B2 lineage | 0.500 | 0.500 | 0.500 | 0.500 |
| B3 catalogue | 0.744 | 0.919 | 0.897 | 0.866 |
| B4 recurrence | 0.906 | 0.951 | 0.953 | undef |
| B5 ESM-2 | 0.909 | 0.951 | 0.952 | 0.908 |
| B6 position | 0.765 | 0.931 | 0.910 | 0.873 |
| B7 combined | 0.911 | 0.951 | 0.950 | 0.910 |

**Strongest baseline per fold (selected on test AUROC for description only; the final gate must select on training CV, not test):**

| Fold | Best baseline | AUROC |
|---|---|---|
| L1 | B7 combined | 0.911 |
| L2 | B7 combined | 0.951 |
| L3 | B4 recurrence | 0.953 |
| L4 | B7 combined | 0.910 |

## 4. AUPRC by fold (secondary; prevalence differs by fold)

| Baseline | L1 | L2 | L3 | L4 |
|---|---|---|---|---|
| B1 prevalence | 0.255 | 0.587 | 0.512 | 0.405 |
| B2 lineage | 0.255 | 0.587 | 0.512 | 0.405 |
| B3 catalogue | 0.619 | 0.927 | 0.896 | 0.837 |
| B4 recurrence | 0.854 | 0.954 | 0.951 | undef |
| B5 ESM-2 | 0.859 | 0.955 | 0.949 | 0.891 |
| B6 position | 0.652 | 0.937 | 0.910 | 0.846 |
| B7 combined | 0.866 | 0.955 | 0.949 | 0.894 |
| prevalence | 0.255 | 0.587 | 0.512 | 0.405 |

## 5. Spearman ρ with log2 MIC midpoint (co-primary, provisional)

| Baseline | L1 | L2 | L3 | L4 |
|---|---|---|---|---|
| B1 prevalence | — | — | — | — |
| B2 lineage | — | — | — | — |
| B3 catalogue | 0.543 | 0.799 | 0.744 | 0.768 |
| B4 recurrence | 0.673 | 0.831 | 0.818 | undef |
| B5 ESM-2 | 0.679 | 0.821 | 0.803 | 0.788 |
| B6 position | 0.574 | 0.816 | 0.767 | 0.778 |
| B7 combined | 0.678 | 0.820 | 0.801 | 0.790 |

B1/B2 are constant within a fold, so ρ is undefined. The midpoint ρ is not interval-aware; the final co-primary analysis needs an interval-censored method.

## 6. Fold-mean summary

Means below use **powered folds only** and skip undefined B4.

| Baseline | mean AUROC | mean AUPRC | mean ρ | min AUROC | max AUROC | folds |
|---|---|---|---|---|---|---:|
| B1 prevalence | 0.500 | 0.440 | — | 0.500 | 0.500 | 4 |
| B2 lineage | 0.500 | 0.440 | — | 0.500 | 0.500 | 4 |
| B3 catalogue | 0.856 | 0.820 | 0.713 | 0.744 | 0.919 | 4 |
| B4 recurrence | 0.937 | 0.919 | 0.774 | 0.906 | 0.953 | 3 |
| B5 ESM-2 | 0.930 | 0.913 | 0.773 | 0.908 | 0.952 | 4 |
| B6 position | 0.870 | 0.836 | 0.734 | 0.765 | 0.931 | 4 |
| B7 combined | 0.930 | 0.916 | 0.772 | 0.910 | 0.951 | 4 |

## 7. Pooled out-of-fold (secondary)

All test rows concatenated (B4 covers only its defined folds; see the note below). Pooled AUROC mixes fold prevalences and is not the primary estimand.

| Baseline | n | AUROC | CI low | CI high | AUPRC | ρ |
|---|---:|---|---|---|---|---|
| B1 prevalence | 9,448 | 0.414 | 0.403 | 0.426 | 0.433 | -0.133 |
| B2 lineage | 9,448 | 0.414 | 0.403 | 0.426 | 0.433 | -0.133 |
| B3 catalogue | 9,448 | 0.886 | 0.878 | 0.894 | 0.891 | 0.683 |
| B4 recurrence | 4,587 | 0.946 | 0.938 | 0.953 | 0.953 | 0.767 |
| B5 ESM-2 | 9,448 | 0.928 | 0.922 | 0.934 | 0.933 | 0.719 |
| B6 position | 9,448 | 0.899 | 0.891 | 0.906 | 0.902 | 0.704 |
| B7 combined | 9,448 | 0.930 | 0.924 | 0.936 | 0.934 | 0.736 |

> In the all-fold pooled table, B4 covers L1, L2, L3; in the powered-only table it covers L1, L2, L3. It is undefined on L4 and is not comparable to B7 on all rows.

> **Pooling warning.** B1/B2 are constant within each fold (AUROC 0.5), but their pooled AUROC can depart from 0.5 when fold prevalences differ. That is Simpson's paradox, not skill.

## 8. Paired cluster bootstrap: B7 minus each baseline

Positive Δ means B7 is better. `p(Δ≤0)` is the one-sided paired bootstrap probability; 1,000 subject-cluster resamples. Undefined-B4 folds are omitted.

| Fold | Baseline | Δ AUROC | CI low | CI high | p(Δ≤0) |
|---|---|---|---|---|---|
| L1 | B1 prevalence | +0.411 | +0.371 | +0.445 | 0.0010 |
| L1 | B2 lineage | +0.411 | +0.371 | +0.445 | 0.0010 |
| L1 | B3 catalogue | +0.166 | +0.128 | +0.208 | 0.0010 |
| L1 | B4 recurrence | +0.005 | -0.000 | +0.014 | 0.0320 |
| L1 | B5 ESM-2 | +0.002 | -0.001 | +0.005 | 0.1079 |
| L1 | B6 position | +0.145 | +0.106 | +0.185 | 0.0010 |
| L2 | B1 prevalence | +0.451 | +0.444 | +0.458 | 0.0010 |
| L2 | B2 lineage | +0.451 | +0.444 | +0.458 | 0.0010 |
| L2 | B3 catalogue | +0.032 | +0.027 | +0.038 | 0.0010 |
| L2 | B4 recurrence | +0.000 | -0.001 | +0.001 | 0.3936 |
| L2 | B5 ESM-2 | +0.000 | -0.001 | +0.002 | 0.3337 |
| L2 | B6 position | +0.020 | +0.016 | +0.025 | 0.0010 |
| L3 | B1 prevalence | +0.450 | +0.434 | +0.466 | 0.0010 |
| L3 | B2 lineage | +0.450 | +0.434 | +0.466 | 0.0010 |
| L3 | B3 catalogue | +0.053 | +0.038 | +0.070 | 0.0010 |
| L3 | B4 recurrence | -0.003 | -0.009 | +0.000 | 0.9041 |
| L3 | B5 ESM-2 | -0.001 | -0.007 | +0.002 | 0.6274 |
| L3 | B6 position | +0.040 | +0.025 | +0.055 | 0.0010 |
| L4 | B1 prevalence | +0.410 | +0.401 | +0.418 | 0.0010 |
| L4 | B2 lineage | +0.410 | +0.401 | +0.418 | 0.0010 |
| L4 | B3 catalogue | +0.044 | +0.037 | +0.050 | 0.0010 |
| L4 | B5 ESM-2 | +0.001 | +0.001 | +0.002 | 0.0010 |
| L4 | B6 position | +0.036 | +0.030 | +0.042 | 0.0010 |
| pooled | B1 prevalence | +0.516 | +0.504 | +0.528 | 0.0010 |
| pooled | B2 lineage | +0.516 | +0.504 | +0.528 | 0.0010 |
| pooled | B3 catalogue | +0.045 | +0.039 | +0.050 | 0.0010 |
| pooled | B4 recurrence | +0.001 | -0.000 | +0.003 | 0.0539 |
| pooled | B5 ESM-2 | +0.003 | -0.001 | +0.007 | 0.0829 |
| pooled | B6 position | +0.032 | +0.026 | +0.037 | 0.0010 |

Pooled B4 comparisons use only L1, L2, L3; the other folds are excluded because B4 is undefined there.

## 9. Unmatched permutation null for B7

Training labels permuted, test labels fixed, 200 permutations per fold.

| Fold | Observed AUROC | Null mean | Null q95 | p | n perm |
|---|---|---|---|---|---:|
| L1 | 0.911 | 0.516 | 0.869 | 0.0050 | 200 |
| L2 | 0.951 | 0.471 | 0.904 | 0.0050 | 200 |
| L3 | 0.950 | 0.559 | 0.895 | 0.0050 | 200 |
| L4 | 0.910 | 0.478 | 0.850 | 0.0050 | 200 |

This is a sanity check only. The pre-registered `gene × lineage × homoplasy-decile` matched null is reserved for the B8 gate; no B8 is fitted here.

## 10. What this means

1. **B7 powered-fold mean AUROC is 0.930.** The strongest fully-covered single-source baseline is B5 ESM-2 at 0.930 (Δ = +0.001, a tie at this precision); B3 (catalogue carrier) is 0.856.
2. **B4 availability and performance differ by drug.** Powered-fold means are B4 0.937 on L1, L2, L3 and B5 0.930 on L1, L2, L3, L4. B4 is undefined on L4 because the training folds have fewer than two assigned sublineages, so its mean is not directly comparable to B7's on the full powered set.
3. **B7 beats B3 with a CI excluding zero on 4/4 powered folds.** The catalogue rule is the clinical baseline the model must improve on.
4. **B7 adds little over B4 where B4 exists.** Mean paired Δ(B7−B4) = +0.001 across L1, L2, L3 (range -0.003 to +0.005). The union's gains are mainly over B3 and B6, not over the strongest single-source feature.
5. **B7 mean ρ is 0.772, below the best fully-covered single-source mean ρ of 0.773 (B5 ESM-2); Δ = -0.001 (essentially tied).** AUROC and ρ are co-primary and need not agree; an AUROC gain that lowers ρ is not a free win.
6. **All four folds are powered**, so every fold contributes to the primary comparison.
7. **The permutation floor is p = 0.0050.** The unmatched null is a sanity check, not the B8 gate.

## 11. Caveats and what is deliberately not claimed

- **Lineage-marker exclusion.** `gyrA` E21Q, `gyrA` G668D, `gyrA` S95T, and `katG` R463L are near-universal lineage markers. They are removed from B4/B5/B6 because max-over-positions would otherwise collapse to a gene-level "any mutation" feature, which `PRE_REGISTRATION.md` bans. They remain in the raw table and are not features. **This exclusion was introduced after a smoke test and before the full run; it is a post-hoc design choice, disclosed in the amendment.**
- **Promoter variants.** Coding variants use the amino-acid residue; promoter/intergenic eligible variants use the nucleotide `POSITION`. The gene is part of every key. Promoter positions enter B4/B6 only: there are no WHO-2021 promoter R entries for these drugs, and B5 has no residue to score.
- **B4 is a coarse proxy.** It counts distinct training sublineages per position. It is undefined when the training folds contain fewer than two assigned sublineages (here: L4). In those folds B7 omits B4 rather than substituting an any-mutation feature. Because `SUBLINEAGE_NAME` is populated almost entirely in L4, B4 for the L1–L3 held-out folds is estimated from the L4 training sublineages; it is not a balanced pan-lineage homoplasy estimate.
- **B5 is per-residue ESM-2 intolerance**, not a mutation-specific embedding or a zero-shot variant-effect score. B4 and B5 are correlated by construction: both are max-over-carried-positions, and positions that recur across sublineages tend to be ESM-2-intolerant. Their similar fold means are not two independent signals.
- **Interval censoring.** 3653/9448 MICs are censored; ρ uses the log2 midpoint and is provisional.
- **No B8.** Stage 0.5 failed its frozen gate (`analysis/results/stage0_5/STAGE0_5_REPORT.md`), so no structural, pocket, or stability feature enters any model here.
- **No temporal claim.** S1 is lineage-held-out, not temporal.

