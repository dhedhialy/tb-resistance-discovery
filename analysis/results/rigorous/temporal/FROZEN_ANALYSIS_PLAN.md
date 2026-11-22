# FROZEN ANALYSIS PLAN - WHO third-edition temporal test

**Status:** frozen before the WHO third-edition catalogue is opened.
**Author:** Aly Dhedhi
**Date frozen:** 2026-11-21
**Protocol context:** extends `PROTOCOL.md`; read it first.

This file is the pre-registration for the final temporal test. It is committed
(and therefore hashed in git history) *before* the third-edition data is
downloaded or inspected. If any part changes afterwards, the change is recorded
in the Amendment log at the bottom and the git history shows it.

---

## 1. Question

Does EFM rank residues that a *later* WHO catalogue newly grades resistant
higher than (a) strong simple baselines and (b) a matched null? This is a
question about forecasting, not about fitting.

## 2. Data (fixed before opening)

- Train labels: WHO 2021 catalogue R residues (`data/who/who_2021_mutations.csv`).
  Earlier edition of the same source is the only training signal.
- Test labels: residues newly graded **R** in the WHO third edition that were
  not R in 2021, restricted to the 6,350-residue EFM panel. The pinned GARC file
  and its SHA-256 are recorded in `temporal_third_edition_metrics.json` on the
  day it is run.
- Features: `analysis/results/hotspot_model/residue_hotspot_data.csv`, the
  conservative 16-feature set only. `inner_distance`, `drug_proximity` and
  `drug_distance` are excluded (they are derived from known resistance sites and
  are leaky in a temporal test).
- Forecast pool: all panel residues that are *not* 2021 R. Test labels and pool
  are never modified by any null.

## 3. Models compared (all fixed; no tuning after seeing test)

Each is fit on 2021 R vs the rest of the training rows, then scored on the pool.

| ID | Model | Definition |
|---|---|---|
| M1 | EFM | XGBoost, conservative features, fixed hyperparameters from `PROTOCOL.md` §4, Platt calibration |
| B1 | gene_prior | P(R \| gene) from 2021 labels only |
| B2 | nearest_known | negative distance to nearest 2021 R residue, same gene first, else global |
| B3 | homoplasy | `homoplasy_alleles` alone |
| B4 | gene_homoplasy | within-gene percentile rank of `homoplasy_alleles` |

B1-B4 are the baselines named in the Davidson plan. B4 is the matched baseline
that beat EFM in the cross-sectional decomposition, so it is the one that matters.

## 4. Primary metric and statistics

- **Primary:** AUPRC on the forecast pool, with a 95% bootstrap CI (1,000
  resamples). AUPRC is primary because positives are rare.
- **Secondary:** AUROC, top-20/50/100 recall, median rank.
- **Gene-aware interval:** cluster bootstrap by gene, reported alongside.
- **Matched null:** training labels permuted within (gene, homoplasy decile)
  strata, refit, rescore the fixed pool. 200 permutations. The temporal
  label-shuffle null is also reported for continuity.
- **Power:** report the number of test positives, the AUPRC CI width, and the
  per-gene positive counts. If fewer than 2 genes carry >= 5 test positives, the
  result is labelled *underpowered / single-gene-dominated* regardless of p.

## 5. Pre-specified success criteria (all must hold for a "forecasting" claim)

1. EFM AUPRC CI lower bound exceeds the random baseline (test positive rate).
2. EFM AUPRC point estimate exceeds **every** baseline in §3 (including B4).
3. EFM beats the matched null at p < 0.05.
4. At least 2 genes contribute >= 5 test positives (power gate).

If 1-3 pass but 4 fails: "positive but single-gene-dominated; not headline."
If EFM does not beat B4: the claim is "no forecasting skill beyond gene identity
and site recurrence," which is a reportable result, not a failure to hide.

## 6. What is NOT allowed after freezing

- No adding or removing features, models, or baselines.
- No changing the metric, folds, or null.
- No subsetting the test set to genes that look good.
- No re-running with different hyperparameters and reporting the best.

Re-running the *same* pipeline for reproducibility is fine. Any deviation goes
in the Amendment log with the reason and is shown in the paper.

## 7. Known limitations carried in

- Homoplasy genomes overlap the CRyPTIC validation cohort by 41.9%, and the
  underlying assembly genomes are not available in this workspace to recompute;
  the VCF-derived part was re-checked with the 49 overlapping isolates excluded.
- gyrB numbering: H37Rv residue 538 is Q; WHO entries use a different gyrase
  numbering. This test uses raw H37Rv positions from the panel.
- The earlier 2021->2023 test had three model peeks (documented in
  `HONEST_REPORT.md`). The third edition is a fresh test set and is run once.

## Amendment log

(none yet)
