# Epistasis Project — Frozen Analysis Plan v1.0

**Project.** Uncoupling epistatic rescue from single-point pathogenicity: a
distance-gated graph attention network predicts S450L-specific compensatory
variants in the *Mycobacterium tuberculosis* RNA polymerase.

**Freeze date.** 2026-11-21. This plan is written after inspecting the raw
case–case enrichment table (a data-quality check) and before any model was
trained. No model performance has been observed.

---

## 1. Question

Among nonsynonymous `rpoA`/`rpoC` variants observed in clinical isolates, does
structural context — proximity to the primary rifampicin-resistance lesion
rpoB S450L in the 5UHC holoenzyme — predict which variants are S450L-specific
compensatory candidates, beyond what an isolated variant-effect prior predicts?

## 2. Cohort and label (fixed)

Source: CRyPTIC `MUTATIONS.csv.gz` (release June 2022, reuse table), 500,649
rpoA/rpoB/rpoC rows, 41,770 isolates with a nonsynonymous rpoABC variant.

- **Cases:** isolates whose *sole* nonsynonymous rpoB variant is `S450L`
  (n = 10,933).
- **Controls:** isolates whose sole nonsynonymous rpoB variant is any other
  single substitution (n = 7,662). This case–case design removes lineage
  markers that are shared across rpoB genotypes.
- **Candidate variants:** nonsynonymous rpoA/rpoC variants carried by at least
  10 isolates across cases + controls (n = 127 after sequence validation).
- **Label:** `1` if odds ratio ≥ 2 and Fisher exact p < 0.01 (S450L-specific
  enrichment); `0` otherwise. Positives = 95, negatives = 32.

The label is an epidemiological definition of compensatory candidacy. CRyPTIC
contains no growth-velocity measurement, so "fitness" is operationalised as
S450L-specific enrichment, the standard population-genetic signature of
compensatory selection.

## 3. Structural graph (fixed)

PDB 5UHC. One copy of each subunit: rpoA chain A (347), rpoB chain C (1172),
rpoC chain D (1316); 2,835 nodes. Undirected Cα edges at ≤ 8.0 Å (26,770
directed edges). Unresolved residues are attached to their nearest resolved
sequence neighbour. In addition, every node receives a **lesion edge** to
rpoB S450 with its true Cα distance, so the distance gate can express
proximity to the primary lesion.

## 4. Prior (fixed)

AlphaMissense has no *M. tuberculosis* release (human proteome only). The
open, locally reproducible equivalent is the ESM-2 650M masked-marginal
log-likelihood ratio, `log p(mut) − log p(wt)`, computed with a single masked
residue. This is the isolated variant-effect prior used by Model 1.

## 5. Models (fixed)

1. **Prior alone** — ESM-2 masked-marginal score.
2. **Additive MLP** — per-variant sequence features only: ESM prior, wild-type
   masked log-probability (conservation), relative SASA, Kyte–Doolittle
   hydrophobicity, volume, charge, helix/strand propensity, H-bond capacity,
   relative position, interface flag, log degree, and the seven substitution
   deltas. No graph, no 3D distance.
3. **Distance-gated GAT** — the same node features on the 8 Å graph, plus a
   lesion flag at rpoB S450 and the variant's prior/deltas at its own node.
   Attention logits are shifted by `−d_ij` (equivalent to multiplying by
   `exp(−d_ij)` inside the softmax). Four layers, residual connections.

## 6. Evaluation (fixed)

- **Split:** 5-fold `StratifiedGroupKFold` grouped by residue position, so no
  position appears in both train and test.
- **Metrics:** AUROC and AUPRC, pooled out-of-fold; 2,000-sample bootstrap 95%
  CI resampling variants.
- **Null:** 1,000 label permutations within the same fold structure; report
  empirical p for each model.
- **Primary comparison:** GAT vs additive MLP, paired bootstrap ΔAUROC.
- **Sensitivity:** (a) positives vs the 6 cleanly depleted variants only;
  (b) Spearman correlation between model score and log odds ratio across all
  127 variants.
- **Supplementary control:** logistic regression on `[ESM prior, distance to
  S450]` to test whether the GAT adds anything beyond a single distance term.

## 7. Decision rule

The structural hypothesis is supported if the GAT beats the additive MLP with
a paired-bootstrap 95% CI excluding zero and beats the prior-alone model. If
the distance-logistic control matches the GAT, the report will state that the
gain is attributable to lesion proximity rather than to multi-hop graph
message passing.

## 8. What will not be done

No hyperparameter search on the test folds. No relabelling after seeing model
scores. No claim that the model predicts clinical fitness, MIC, or treatment
outcome. No claim that AlphaMissense was used.

---

## Post-hoc note (2026-11-25): the label is the bottleneck

Not part of the frozen plan; recorded after examining the shipped variant table
(`scripts/41_epistasis_targets.py` → `epistasis_targets.json`).

- The binary label is a hard cut (`OR >= 2 and Fisher p < 0.01`) on
  `n_cases`/`n_controls`. `n_cases/(n_cases+n_controls)` alone reproduces it
  out-of-fold at AUROC 0.978, and `[ESM prior, frac, total]` at 0.941.
- The ESM prior alone has near-zero rank alignment with the continuous targets
  (Spearman -0.02 vs log-OR, -0.06 vs prevalence difference).
- Recomputing enrichment from each fold's training rows only reproduces 64.6%
  of the stored labels and leaves 50 positives, not 95.

Implication: model AUROC near 0.5 here reflects a coarse, count-driven target,
not a failed architecture. The next step is a count-independent phenotype (MIC
or a growth/competitive-fitness assay) or a much larger cohort, before any
structural-epistasis claim. The frozen decision rule in §7 stands as written for
the current label.
