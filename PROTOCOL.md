# Pre-registered evaluation protocol

This file is committed **before** the rigorous evaluation is run. It fixes the
metric, folds, baselines, and success criteria so that no later choice can be
made to recover the legacy numbers. If a result here disagrees with the README
v1 numbers, the result here wins and the README is corrected to match.

Frozen legacy reference: git tag `legacy-baseline-v1`.

## 1. Labels (provenance)

- Positive residues are defined **only** from the WHO mutation catalogue
  (`source in {WHO, inhA_catalog}` in `positives_whitelisted.csv`), pinned to the
  WHO catalogue **2023 edition** (2nd ed.; `GTB-tbsequencing/mutation-catalogue-2023`).
  The 27-residue list is frozen in `analysis/results/rigorous/labels_who.csv`.
- Residues whose only evidence is CRyPTIC (`source = CRyPTIC_Tier1/Tier2`) are
  **removed from the label set**. They remain available as *independent
  validation* only.
- Label residues and validation isolates are separate data streams. No CRyPTIC
  phenotype is allowed to influence a label, a feature, or a fold assignment.
- The label file is hashed (SHA-256) and the hash is written next to the metrics.

## 2. Accession-level overlap check

Before any metric is reported, verify that the homoplasy source genomes and the
CRyPTIC validation isolates do not overlap. Genome identifiers from the
homoplasy VCF (`data/demo/drprg_sparse.vcf.gz`) are normalised to the CRyPTIC
`site.NN.subj.X.lab.Y.iso.N` form and intersected with the 12,287 CRyPTIC
`UNIQUEID`s. The overlap count and percentage are reported. If overlap > 0,
homoplasy features are flagged as validation-contaminated and a leave-out
sensitivity run is required before the homoplasy baseline is treated as clean.

## 3. Primary metric

- **Primary:** out-of-fold (OOF) AUPRC, with a 95% bootstrap confidence interval
  (1,000 resamples over residues). AUPRC is primary because positives are rare
  (27 / ~6,350).
- **Secondary:** OOF AUROC with the same bootstrap CI.
- No in-sample scores are reported as performance anywhere. The full-model
  ranking previously shown in the README is relabelled **training fit**.

## 4. Folds

- `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`.
- Groups are `(gene, residue_pos // 5)`, so a held-out test fold never contains
  a residue within 5 positions of a training residue in the same gene. This is
  the practical form of leave-one-residue-out: neighbouring positions cannot
  leak.
- Feature scaling and probability calibration are fit **inside** each training
  fold only. Calibration uses `CalibratedClassifierCV(method="sigmoid", cv=5)`
  on the training fold.
- Model hyperparameters are held at the published values
  (`XGBClassifier(scale_pos_weight=10, max_depth=6, learning_rate=0.05,
  n_estimators=300, subsample=0.8, colsample_bytree=0.8)`). They are **not**
  tuned to recover legacy numbers.

## 5. Baselines (same folds, same metric)

Scored under the identical fold split and metric:

1. **homoplasy only** — rank by `homoplasy_alleles`.
2. **pocket distance only** — rank by `drug_proximity` (equivalently
   `-drug_distance`).
3. **same-codon rule** — a candidate is called positive if its codon is a known
   resistance codon. Applied at the mutation-forecast level and reported as the
   fraction of the published top-ranked novel candidates that this rule alone
   recovers.

## 6. Significance tests

- **Permutation test:** 1,000 label shuffles, recompute OOF AUROC each time,
  report empirical p = (#perm ≥ real + 1) / (n + 1). The real statistic uses the
  same blocked folds.
- **Matched null:** permute labels only among residues matched on sequence
  position and homoplasy decile, recompute, report empirical p.
- The CRyPTIC-tier matched null of v1 cannot be rerun here (the 1.5 GB mutation
  matrix is not in the repo); it is marked *not evaluated* rather than carried
  forward.

## 7. Docking (illustration only unless calibrated)

Docking ΔΔG is **not** called validation of resistance unless known-resistant
and matched-neutral mutations are run through the identical pipeline and ΔΔG
separates them with a bootstrap AUROC CI that excludes 0.5. Vina error (~2
kcal/mol) exceeds the +0.15 ΔΔG threshold, so the threshold alone is not
evidence. Absent control separation, docking is labelled *docking-supported
hypothesis*.

## 8. Success criteria

The model supports a forecasting claim only if, on OOF scores:

- AUPRC CI lower bound exceeds the positive rate (0.0043), **and**
- OOF AUPRC point estimate exceeds the best baseline point estimate, **and**
- the permutation and matched-null p-values are < 0.05.

If the model does not clear these bars, the README/paper claim is narrowed to
the level the numbers support. A lower rigorous number is preferred to a higher
in-sample one.

## 9. Non-goals / explicitly blocked

- WHO 2021-vs-2023 temporal test: pinned catalogues under `data/who/`
  (see `CATALOGUE_PROVENANCE.md`). **Primary report:** first-look AUPRC 0.507
  (10/18 in top-20); see `analysis/results/rigorous/temporal/HONEST_REPORT.md`.
  Later 0.670/0.824 runs on the same 18 residues are exploratory (test set
  partly spent; not git-frozen before tuning). Fresh test: WHO 3rd edition
  (Oct 2026) when a pinned GARC/Graded list is available.
- Running the model inside Mantis is out of scope; Mantis surfaces frozen
  outputs (visualisation), consistent with `PAPER_OUTLINE.md` §5.4.

## Amendment log (not retroactive; history must show this)

- This protocol was written **before** the rigorous run (`19_rigorous_eval.py`)
  was executed, and is committed before the results. Any change made after the
  results were seen is listed here rather than silently applied.
- **Post-hoc edit:** §1 was amended after the run to name the pinned catalogue
  edition (WHO mutation catalogue 2023, 2nd ed.) explicitly, instead of referring
  only to the frozen label file. No method, metric, fold, or threshold changed.
- No other section was edited after seeing results. Docking calibration
  (`20_docking_controls.py`, §7) was specified by the reviewer and its verdict
  follows the pre-stated rule: CI including 0.5 ⇒ illustration only.
- **Post-hoc finding (leakage audit, `scripts/39_leakage_ablation.py`):**
  `inner_distance`, `drug_proximity` and `contact_density_seq` are computed from
  per-gene pocket/core residue lists that were partly assembled from known
  resistance positions (`04d_docking_features.py` `POCKET_RESIDUES`,
  `04_resistance_forecasting.py` `CORE_BINDING_RESIDUES`). 25/27 WHO-only
  positives fall inside those lists, and the in-pocket positive rate (8.9%) is
  ~300x the out-of-pocket rate (0.03%). Dropping the pocket-derived features
  gives OOF AUROC 0.770 and, crucially, matched-null p = 0.84 instead of 0.10.
  The headline OOF number is therefore an upper bound; §1's "no CRyPTIC
  phenotype influences a feature" holds, but a curated known-resistance list
  does influence these three features. The temporal headline (§9) already
  excludes them; the third-edition test (FROZEN_ANALYSIS_PLAN.md §2) does too.
