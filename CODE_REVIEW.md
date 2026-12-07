# Code review — freeze baseline + holdout integrity

**Author:** Aly Dhedhi  
**Branch:** `cursor/code-review-visual-93f6`  
**Base:** `main` @ `c5e5db3` (legacy freeze before rigorous re-evaluation)  
**Review date:** 2026-12-07

This review is the entry point for bot and human reviewers looking at the
holdout / re-evaluation work. It does **not** invent new metrics.

---

## Scope of this PR

| Area | Change |
|------|--------|
| Authorship | Sole author Aly Dhedhi (Kellis Lab co-attribution removed again after `main` rewrite) |
| Holdout suite | `scripts/17_temporal_holdout_integrity.py`, `scripts/18_cryptic_temporal_split.py` |
| Artifacts | `analysis/results/holdout_integrity/*`, WHO 2021/2023 GARC CSVs |
| Visual | `review_visual.html` — single-page holdout integrity dashboard |
| Docs | This file + holdout report |

Open **one** PR for review. Do not open mass PRs.

---

## What `main` currently is

Commit message on tip: *freeze: legacy baseline before rigorous re-evaluation
(WHO-only labels, residue-held-out CV)*.

That freeze keeps the publication package (paper, figures, viewer, metrics)
as a known baseline. The holdout suite on this branch is the first rigorous
check against that baseline: WHO 2021 → 2023 temporal split with leakage-free
controls.

---

## Review checklist for bots / humans

### Must pass (integrity)

- [ ] Train/test split is WHO 2021 G1/G2 → newly Assoc-w-R in WHO 2023 only
- [ ] gyrB QRDR-B pocket for `inner_distance` is **461–499** (not 495–556)
- [ ] pncA core is catalytic / Fe-site residues (not the whole 1–186 domain)
- [ ] Features are within-gene z-scored before training (blocks gene-identity shortcut)
- [ ] Pool metrics exclude train positives from the ranked list
- [ ] Label shuffle: **0 / 200** exceedances of model AUPRC
- [ ] gyrB S447 miss is **explained, not patched**

### Must not claim

- [ ] Do **not** claim within-gene discovery of new pncA positions (AUROC ≈ 0.39)
- [ ] Do **not** treat gyrA 89 / rpoB 438 as statistics (n=1 anecdotes)
- [ ] Do **not** lead with global top-K alone (train positives occupy the top)

### Defendable headline numbers

| Metric | Model | Distance baseline |
|--------|-------|-------------------|
| Pool AUPRC | **0.186** | 0.015 |
| Pool AUROC | **0.946** | 0.854 |
| Top-100 new residues | **15 / 20** | **0 / 20** |

Full write-up: `analysis/results/holdout_integrity/HOLDOUT_INTEGRITY_REPORT.md`  
Machine-readable: `analysis/results/holdout_integrity/metrics.json`  
Visual: open `review_visual.html` in a browser.

---

## Code smell watchlist (for reviewers)

1. **Pocket definitions** in forecasting / holdout scripts — domain-wide pncA
   previously forced `inner_distance=0` for every residue; keep catalytic-only.
2. **Pool vs global ranks** — any new figure that shows only global rank is
   misleading for temporal holdout.
3. **CRyPTIC prospective set** — exclude LoF-flooded genes (katG, pncA) from
   the headline non-pncA check; pocket-gene FDR set is the intended one.
4. **Authorship** — README / PAPER_OUTLINE / EXECUTIVE_SUMMARY / viewer must
   stay sole-author after any future `main` rewrite.
5. **Frozen CV metrics on `main`** — do not re-quote Stage-2 AUROC/AUPRC from
   the freeze as if they were the temporal holdout result.
6. **CRyPTIC** — headline non-pncA numbers come from `cryptic_pocket_metrics.json`
   (n=70). Do not use the katG-inclusive FDR dump or the near-null
   `cryptic_temporal_metrics.json` as the paper lead.
7. **Re-run safety** — `scripts/17_*.py` writes `HOLD_OUT_RUN_SUMMARY.md` and must
   **not** overwrite the hand-curated `HOLDOUT_INTEGRITY_REPORT.md`.

---

## How to re-run

```bash
# Requires feature tables + sklearn/xgboost from environment.yml
python scripts/17_temporal_holdout_integrity.py
python scripts/18_cryptic_temporal_split.py
```

Artifacts land in `analysis/results/holdout_integrity/`.

---

## Bot review intent

This PR is meant to be inspected by automated review bots (Bugbot, security
review, and any CI reviewers enabled on the repo). Each bot should look at:

1. Leakage / data contamination in the holdout scripts
2. Whether reported numbers match `metrics.json`
3. Whether paper-facing claims in the holdout report overreach the stats
4. Authorship and secret/credential hygiene

One PR. Multiple bots on that PR. Not one PR per bot.
