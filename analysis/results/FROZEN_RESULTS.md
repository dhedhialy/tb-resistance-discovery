# Frozen TB results

All numbers from committed artifacts. No experiment was run after this summary.

## B1-B7 baselines (fold-mean AUROC)

| Drug | B3 | B4 | B5 | B6 | B7 | Folds |
|---|---|---|---|---|---|---|
| RIF | 0.941 | 0.960 | 0.960 | 0.956 | 0.967 | 4 |
| INH | 0.856 | 0.937 | 0.930 | 0.870 | 0.930 | 4 |
| MXF | 0.876 | 0.908 | 0.807 | 0.900 | 0.912 | 4 |

MXF fold-mean includes L1/L3 (report-only); the powered-only B7 estimate is 0.930 on L2/L4.

## B5v (variant-specific ESM-2)

- RIF union swap: B7 old 0.9667 -> B7v 0.9673 (paired delta +0.0006; L4 only, p=0.001).
- RIF standalone B5v 0.966 vs B5 0.960 fold mean.
- INH B7v-B7 +0.001 (wash); MXF +0.017 (L4 only, +0.032).
- Coverage: rpoB 1,141 variants; katG 836 cohort variants (822 scored); gyrA 450/450; gyrB 374/374; inhA 129/129.

## Interval-censored MIC + matched null

| Drug | n | midpoint rho | censored C | beta [95% CI] | null p |
|---|---|---|---|---|---|
| RIF | 8,885 | 0.746 | 0.785 | +7.88 [+7.74, +8.25] | 0.0050 |
| INH | 9,448 | 0.736 | 0.750 | +7.57 [+7.45, +7.74] | 0.0050 |
| MXF | 5,809 | 0.329 | 0.598 | +7.38 [+7.14, +7.60] | 0.0050 |

p = 0.005 is the 200-permutation floor. The null matches on lineage x mutation-count decile, not full phylogeny.

## Transfer checks

RIF -> RFB (rpoB B7 union), per fold:

| Fold | RFB R/S | transfer AUROC | native AUROC | delta |
|---|---|---|---|---|
| L1 | 89/454 | 0.943 | 0.944 | -0.001 |
| L2 | 1602/1913 | 0.977 | 0.975 | +0.001 |
| L3 | 306/484 | 0.950 | 0.959 | -0.009 |
| L4 | 1184/3932 | 0.961 | 0.964 | -0.003 |

- Fold-mean transfer 0.958 vs native 0.961.

Gene-agnostic S3 variant check (descriptive):

- Train 354 variants (326 R); test 31 (18 R) from gyrA, gyrB.
- Held-out AUROC 0.859. descriptive only: held-out pool is tiny and gene-imbalanced.

## Honest negatives and caveats

- Stage 0.5 structural gate failed; B8 dropped (analysis/results/stage0_5/STAGE0_5_REPORT.md).
- n=74 NJ homoplasy subset is a mechanics check only (B4-old 0.483 vs B4-new 0.539 is non-evidential).
- pncA/PZA deferred: no PZA MIC data (TB Portals request).
- Midpoint Spearman remains provisional; the censored C and beta are the interval-aware estimates.
- MXF L1/L3 are report-only (power rule).

## Source hashes (SHA-256, first 16 hex)

- `analysis/results/tb_v1/inh_baselines/inh_baseline_bootstrap.json` `769fcd71fe665fd8`
- `analysis/results/tb_v1/inh_baselines/inh_baseline_deltas.csv` `69abcd900b79023a`
- `analysis/results/tb_v1/inh_baselines/inh_baseline_fold_mean.csv` `2e2831167b53b7ae`
- `analysis/results/tb_v1/inh_baselines/inh_baseline_metrics.csv` `e69e1051df4d5da1`
- `analysis/results/tb_v1/inh_baselines/inh_baseline_permutation.json` `2e02ce6cb696d678`
- `analysis/results/tb_v1/inh_baselines/inh_baseline_pooled.csv` `553a8e6e0f2cadf0`
- `analysis/results/tb_v1/inh_baselines/run_manifest.json` `b1a0a8f2d55069d4`
- `analysis/results/tb_v1/mxf_baselines/mxf_baseline_bootstrap.json` `c5847b8a5c229d04`
- `analysis/results/tb_v1/mxf_baselines/mxf_baseline_deltas.csv` `02b1af23cb5dfc67`
- `analysis/results/tb_v1/mxf_baselines/mxf_baseline_fold_mean.csv` `17744ac2e6085e33`
- `analysis/results/tb_v1/mxf_baselines/mxf_baseline_metrics.csv` `ea9d1ccc4c8ea5c4`
- `analysis/results/tb_v1/mxf_baselines/mxf_baseline_permutation.json` `aaae1a6418f41854`
- `analysis/results/tb_v1/mxf_baselines/mxf_baseline_pooled.csv` `b171227aa6ac65d5`
- `analysis/results/tb_v1/mxf_baselines/run_manifest.json` `30c5d4add60706cf`
- `analysis/results/tb_v1/rif_baselines/rif_baseline_bootstrap.json` `bd7410967ad43fba`
- `analysis/results/tb_v1/rif_baselines/rif_baseline_deltas.csv` `2705092e49975a66`
- `analysis/results/tb_v1/rif_baselines/rif_baseline_fold_mean.csv` `828a451cdd9b6bed`
- `analysis/results/tb_v1/rif_baselines/rif_baseline_metrics.csv` `fa4eab11210c06d2`
- `analysis/results/tb_v1/rif_baselines/rif_baseline_permutation.json` `f898fd6f55e7937d`
- `analysis/results/tb_v1/rif_baselines/rif_baseline_pooled.csv` `adfd697ebc955eeb`
- `analysis/results/tb_v1/rif_baselines/run_manifest.json` `5fda432120f37d54`
