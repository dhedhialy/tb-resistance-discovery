# Davidson package

Three documents for a Davidson Fellows submission, built on the audited results in `analysis/results/rigorous/`.

| File | Purpose |
|---|---|
| `EFM_Davidson_Manuscript.tex` / `.pdf` | Full manuscript, honest headline numbers, mentor/affiliation corrected |
| `IMPACT_STATEMENT.md` | Impact / rigor / completeness answers to the mentor's three criteria |
| `MENTOR_BRIEF.md` | One-page non-technical brief for the nominator |

## Ground truth for every number

The protocol is `PROTOCOL.md`; the results are `analysis/results/rigorous/rigorous_metrics.json` and `SUMMARY.md`. The manuscript does **not** use the legacy in-sample figures (AUROC 0.971, "all 32 in the top 32"); those are training fit.

Headline (out-of-fold, pre-registered):

- AUROC 0.865 [0.770-0.953], AUPRC 0.469 [0.275-0.664], random AUPRC 0.0043
- 11/27 positives in top 20, 16/27 in top 50
- unmatched permutation p=0.005; **matched null p=0.0995 (fails)**
- docking separation AUROC 0.500 [0.279-0.724] (chance) -> illustration only

## Build the PDF

```bash
tectonic -X compile davidson/EFM_Davidson_Manuscript.tex
```

## Open items before submission

1. Confirm Prof. Wei's title and the exact Tsinghua unit (the brief uses "Tsinghua University" generically).
2. Resolve the gyrase numbering convention (H37Rv 538 is Q, but a WHO entry is written N538D).
3. Add a figure set if the programme expects figures (the current manuscript is text + tables).
