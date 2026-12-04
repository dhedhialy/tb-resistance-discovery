# Temporal results — read HONEST_REPORT.md first

**Primary (first look):** AUPRC **0.507**, **10/18** in top-20 vs **4/18** best baseline.  
**Not primary:** 0.670 (boosted) and 0.824 (quality) — same 18 residues, post-hoc.  
**Freeze?** No — first look was never git-committed before tuning. Details: [`HONEST_REPORT.md`](HONEST_REPORT.md).  
**Scripts 22b/22c/22d:** written by Cursor agent in this session; explain them yourself.

---

# Temporal QUALITY re-run (self-distance bug fixed) — EXPLORATORY

## Bug that kept scores low

Adding naive `min_distance` to 2021 R residues set **distance = 0 for every
training positive** (self-match). The model learned `dist==0 ⇒ positive` and
then scored 2023-new residues (dist > 0) near zero — AUPRC collapsed to ~0.13.

**Fix:** leave-one-out distance to the nearest *other* 2021 R site in the same gene.

## Scientific claim

> Catalogue-confirmation ranking (WHO 2021 → newly R in 2023), not clinical emergence.

## QUALITY headline (cons + LOO dist + gene prior)

| Metric | Old cons | Boosted | **QUALITY** |
|---|---:|---:|---:|
| AUROC | 0.944 | 0.953 | **0.951** |
| AUPRC | 0.507 | 0.670 | **0.824** |
| AUPRC row CI | — | — | [0.640–0.963] |
| AUPRC gene-aware CI | — | — | [0.134–1.000] |
| Top-20 / 50 / 100 | 10/11/12 | 11/14/15 | **14/15/17** |
| Median rank | 18 | 10 | **10** |
| Without pncA AUPRC (n=3) | 0.389 | 0.556 | **0.667** |
| Label-shuffle | p≤0.005 | p≤0.005 | **p ≤ 0.0050** |

## vs critical baselines

| Baseline | AUPRC | QUALITY beats? |
|---|---:|---|
| gene_prior | 0.121 | **True** |
| nearest_known_2021_R | 0.103 | **True** |
| drug_proximity | 0.014 | yes |
| homoplasy_alleles | 0.007 | yes |

## Per-gene (QUALITY)

| Gene | n | top-20 | top-50 | top-100 | median |
|---|---:|---:|---:|---:|---:|
| gyrA | 1 | 1 | 1 | 1 | 4 |
| gyrB | 1 | 0 | 0 | 0 | 5370 |
| pncA | 15 | 12 | 13 | 15 | 9 |
| rpoB | 1 | 1 | 1 | 1 | 10 |

## Test residue ranks (QUALITY)

| rank | gene | pos | score | loo_dist_2021 |
|---:|---|---:|---:|---:|
| 1 | pncA | 78 | 0.9944 | 2 |
| 2 | pncA | 129 | 0.9939 | 1 |
| 3 | pncA | 114 | 0.9829 | 2 |
| 4 | gyrA | 89 | 0.9665 | 1 |
| 5 | pncA | 140 | 0.9632 | 1 |
| 6 | pncA | 43 | 0.9490 | 1 |
| 7 | pncA | 137 | 0.9026 | 1 |
| 8 | pncA | 100 | 0.9004 | 2 |
| 9 | pncA | 136 | 0.8000 | 1 |
| 10 | rpoB | 438 | 0.7736 | 1 |
| 11 | pncA | 93 | 0.7634 | 1 |
| 12 | pncA | 35 | 0.5870 | 1 |
| 13 | pncA | 163 | 0.4565 | 1 |
| 15 | pncA | 95 | 0.4357 | 1 |
| 34 | pncA | 121 | 0.1174 | 1 |
| 66 | pncA | 61 | 0.0562 | 1 |
| 80 | pncA | 66 | 0.0446 | 1 |
| 5370 | gyrB | 447 | 0.0000 | 14 |

Conservative ensemble alone (no LOO/gene features): AUPRC **0.669**, AUROC **0.953**.

`sufficient_for_headline` remains **False** (pncA-dominated n=18).

## Files

- `temporal_quality.json`
- `temporal_ranked.csv` (`score_quality`, `rank_pool_quality`)
- `scripts/22c_temporal_quality.py`
