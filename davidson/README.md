# Davidson package

Documents for a Davidson Fellows submission, built on the audited results in `analysis/results/rigorous/`.

| File | Purpose |
|---|---|
| `EFM_Davidson_Manuscript.tex` / `.pdf` | 7-page manuscript with 4 figures, honest headline numbers |
| `IMPACT_STATEMENT.md` | Impact / rigor / completeness answers to Dr. Wei's three criteria |
| `MENTOR_BRIEF.md` | One-page non-technical brief for the nominator |
| `figures/` | Four figures generated from the real result JSONs |

## Ground truth

Protocol: `PROTOCOL.md`. Results: `analysis/results/rigorous/rigorous_metrics.json`, `SUMMARY.md`, `signal_decomposition.json`, `temporal/temporal_matched_null.json`.

Headline (out-of-fold, pre-registered):

- AUROC 0.865 [0.770-0.953], AUPRC 0.469 [0.275-0.664], random AUPRC 0.0043
- 11/27 positives in top 20, 16/27 in top 50
- unmatched permutation p=0.005; **matched null p=0.0995 (fails)**
- **signal decomposition:** gene+homoplasy AUROC 0.933 > full model 0.854; paired diff -0.078 [-0.155, -0.016]
- **temporal matched null:** observed AUPRC 0.507 vs null 0.128, p<=0.005 (beats); pncA-dominated, n=18
- docking separation AUROC 0.500 [0.279-0.724] -> Q538L structural claim withdrawn

## Reproduce the new analyses

```bash
python3 scripts/23_signal_decomposition.py
python3 scripts/24_temporal_matched_null.py   # ~200 model refits, a few minutes
```

## Build the PDF

```bash
tectonic -X compile davidson/EFM_Davidson_Manuscript.tex
```

## Open items

1. Age eligibility at the Feb 17, 2027 deadline (verified date from Davidson's eligibility page).
2. Resolve the gyrase numbering (H37Rv 538 is Q; WHO entries use a different convention) and the 41.9% validation overlap.
3. Decide whether the negative decomposition is the headline or a supporting section after the WHO third-edition temporal run.
