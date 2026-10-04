# Publication Metrics (Authoritative)

Generated: 2026-08-24T22:54:17.536605+00:00

## Dataset
- Residues: **6350** across 13 resistance genes
- Positive hotspots: **32** (0.50%)
- Stage 2 features: **18**

## Hotspot Model — Stratified 5-Fold CV (XGBoost, Stage 2)

| Metric | Value |
|--------|-------|
| AUROC | **0.905 ± 0.083** |
| AUPRC | **0.448 ± 0.226** (89× random) |
| Best F1 (per-fold optimal) | **0.526 ± 0.163** |
| Best F1 precision / recall | 0.729 / 0.514 |
| F1 @ threshold 0.5 | 0.414 ± 0.123 |
| Top-20 recall | **0.581** (18/32) |
| Top-50 recall | 0.700 |
| Top-100 recall | 0.729 |

## Precision–Recall (recomputed)

Random baseline (positive rate): **0.005**

### Stratified 5-fold CV (primary)

| Metric | Value |
|--------|-------|
| AUPRC | **0.448 ± 0.226** (89× random) |
| Best F1 | **0.526 ± 0.163** |
| Precision @ best F1 | **0.729** |
| Recall @ best F1 | **0.514** |
| Precision @ threshold 0.5 | 0.572 |
| Recall @ threshold 0.5 | 0.352 |
| Per-fold AUPRC | 0.321 · 0.767 · 0.664 · 0.300 · 0.186 |

### Pooled OOF PR curve (`fig_pr_curve.csv`)

| Metric | Value |
|--------|-------|
| AUPRC | **0.354** |
| Best F1 | 0.449 |
| Precision @ best F1 | 0.647 |
| Recall @ best F1 | 0.344 |
| Precision @ threshold 0.5 | 0.524 |
| Recall @ threshold 0.5 | 0.344 |
| Precision @ recall ≥ 0.25 | **0.667** |
| Precision @ recall ≥ 0.50 | **0.267** |
| Precision @ recall ≥ 0.75 | 0.028 |

*Figure 2C uses a 501-point monotonic precision envelope (`fig_pr_curve.csv`) for smooth visualization; AUPRC label = pooled OOF 0.354.*

### GroupKFold by gene

| Metric | Value |
|--------|-------|
| AUPRC | **0.501 ± 0.230** |
| Precision @ best F1 | 0.558 |
| Recall @ best F1 | 0.689 |
| Per-fold AUPRC | 0.709 · 0.286 · 0.259 · 0.753 |

## GroupKFold by Gene (conservative)

| Metric | Value |
|--------|-------|
| AUROC | **0.888 ± 0.046** |
| AUPRC | **0.501 ± 0.230** |
| Best F1 | 0.593 ± 0.214 |
| Top-20 recall | **0.689** |

## Stage Progression (AUROC)

| Stage | AUROC | AUPRC | Top-20 recall |
|-------|-------|-------|---------------|
| 0 (sequence) | 0.888 | — | — |
| 1 (structural) | 0.906 | 0.205 | 0.386 |
| 2 (XGBoost + drug) | **0.971** | **0.560** | **0.657** |

## CRyPTIC Prospective Validation (12,287 isolates)

- Tier 0 (WHO known): **30**
- Tier 1 (FDR q<0.05): **24**
- Tier 2 (Enriched): **32**
- Tier 3 (No phenotype): **31**
- Tier 4 (Forecast-only): **188**

## Full-Model Ranking (calibrated XGBoost on all residues)

- All 32 positives occupy ranks 1–32
- Top-20 recall: **20/32** (62.5%)
- Top-50 recall: **32/32**
- Top-100 recall: **32/32**
- Score gap (last positive − first negative): **0.4009**

## Matched-null validation
- Tier 1 count: **24** vs null mean 9.3 (p = 0.000999000999000999)

## Vina structural validation (Tier-4 pocket-direct)
- Candidates docked: **32**
- Structurally validated (ΔΔG ≥ 0.15): **10**

## Permutation test
- p = **0.004975124378109453**

## ESM-2 baseline
- ESM-2 only AUROC: **0.6178**
- Full model lift: **+0.2872** AUROC

---
*Source: `python scripts/13_final_publication_audit.py`*
