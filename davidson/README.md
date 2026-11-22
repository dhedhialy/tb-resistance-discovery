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

## Status

- Eligibility: applicant is 16 (as of Nov 2026), under 18 at the Feb 17, 2027 deadline (date verified from Davidson's eligibility page).
- rpoB S450L carrier count: resolved (3,082 in the raw CRyPTIC cache).
- gyrB numbering: resolved (538 = 1998 numbering, 499 = current H37Rv; Q538L withdrawn).
- 41.9% contamination: VCF-derived homoplasy re-checked with the 49 overlapping isolates excluded (changes 140/237 residues); full recompute blocked because the 920 assembly genomes are not on this machine.
- Temporal matched null: run (`scripts/24_temporal_matched_null.py`); observed AUPRC 0.507 vs null 0.128, p<=0.005, but pncA-dominated (n=18).

## Open items

1. Obtain the WHO third-edition catalogue, then run the frozen plan:
   `analysis/results/rigorous/temporal/FROZEN_ANALYSIS_PLAN.md`
   (SHA-256 `5eeab04d...`, committed in `e909f59` before the data is opened).
2. Re-download the assembly genomes if a full contamination-excluded homoplasy recompute is wanted.
