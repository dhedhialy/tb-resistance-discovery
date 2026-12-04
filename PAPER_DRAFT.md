# Leak-controlled resistance baselines for *Mycobacterium tuberculosis*: lineage-held-out evaluation, variant-specific ESM-2, and interval-censored MIC statistics

**Draft v1** -- grounded in `analysis/results/FROZEN_RESULTS.md` (commit `dd9d745`). Every number in this draft traces to a committed artifact; no experiment was run after the freeze.

## Section map

1. Abstract
2. Introduction
3. Cohort, lineage-grouped splits, and pre-registration
4. Baseline ladder B1-B7
5. Variant-specific sequence representation (B5v)
6. Interval-censored MIC estimation and matched null
7. Cross-drug and gene-agnostic transfer
8. Pre-registered negatives
9. Limitations
10. Conclusion
11. Reproducibility appendix
12. Figures and legends

---

## 1. Abstract

Predicting drug resistance in *Mycobacterium tuberculosis* (Mtb) from genome sequence is usually evaluated with random splits, which let near-identical isolates and lineage structure leak between training and test sets. We built a leak-controlled evaluation on the CRyPTIC cohort: four major-lineage-held-out folds (L1-L4) with subject grouping, HIGH-quality phenotypes only, and a frozen pre-registration. On this design we establish a baseline ladder for rifampicin (RIF, n=8,885), isoniazid (INH, n=9,448) and moxifloxacin (MXF, n=6,740, of which 5,809 are in powered folds), covering prevalence, lineage, WHO-catalogue carrier, homoplasy proxy, ESM-2 intolerance, position encoding and their fixed union. The union reaches fold-mean AUROC 0.967 (RIF), 0.930 (INH) and 0.930 on the powered MXF folds. Variant-specific ESM-2 scoring improves the standalone sequence baseline on RIF (0.966 vs 0.960) but adds only +0.0006 to the full union. Because 5,927/8,885 RIF MICs are interval-censored, we replace midpoint rank correlation with a censored concordance index and an interval-censored likelihood fit: RIF C=0.785, INH C=0.750, MXF C=0.598, all clearing a lineage- and mutation-count-matched null at the 200-permutation floor. Within-`rpoB` transfer from RIF to rifabutin is nearly lossless (0.958 vs 0.961 native). A pre-registered structural-encoder gate failed and the structural arm was dropped rather than patched. We report the negatives explicitly: the structural drop, an underpowered phylogenetic-homoplasy subset, and deferred pyrazinamide data.

## 2. Introduction

Resistance in Mtb is driven by a modest set of genes with strong, well-documented variants: `rpoB` for rifamycins, `katG`/`inhA` for isoniazid, `gyrA`/`gyrB` for fluoroquinolones, `pncA` for pyrazinamide. The clinical question is not whether these genes matter, but how much *additional* predictive value sequence context, evolutionary signal or structure provides beyond the catalogue of known variants -- and whether any claimed gain survives honest splitting.

Two leakage risks dominate this literature. First, clonal Mtb isolates are near-identical, so random splits put effectively the same genome in train and test. Second, lineage structure correlates with both phenotype prevalence and variant content, so a model can learn "this is Lineage 2" rather than resistance. We therefore fixed a lineage-held-out design before modeling: four folds, each holding out one major lineage, with all isolates of a subject kept together, and phenotypes restricted to HIGH quality.

This paper is deliberately a baseline and statistics paper, not a claim of a new resistance predictor. Its contributions are:

- A frozen, leak-controlled evaluation on 12,287 phenotyped isolates with a documented baseline ladder.
- Variant-specific ESM-2 features evaluated honestly: a real standalone improvement that does *not* move the combined model.
- Interval-censored MIC statistics replacing midpoint correlation, with a matched null that controls for lineage and mutation burden.
- A near-lossless within-gene cross-drug transfer result (RIF to rifabutin).
- Explicit negatives: a pre-registered structural gate that failed, and an underpowered homoplasy subset reported as a mechanics check only.

## 3. Cohort, lineage-grouped splits, and pre-registration

**Data.** The CRyPTIC cohort provides isolate-level MIC phenotypes and whole-genome variant calls. We use three drugs in Arm A:

| Drug | Genes | Isolates (HIGH, S1) | Subjects | R / S |
|---|---|---|---|---|
| RIF | `rpoB` | 8,885 | 8,690 | 3,435 / 5,450 |
| INH | `katG`, `inhA` | 9,448 | 9,259 | 4,437 / 5,011 |
| MXF | `gyrA`, `gyrB` | 6,740 | 6,661 | 991 / 5,749 |

**Splits.** Four folds hold out one major lineage each (L1-L4). No subject straddles a fold. L6 and unassigned lineages are excluded from the primary folds; 89 isolates were excluded for mixed-lineage subjects, unassigned lineage, or L6.

**Power rule.** A fold is report-only unless it contains at least 50 resistant and 50 susceptible isolates. INH is powered in all four folds. MXF is powered only in L2 and L4; L1 (18 R) and L3 (44 R) are flagged report-only, and the primary MXF statistics use L2/L4 only (n=5,809).

**Phenotype quality.** Only HIGH-quality binary phenotypes enter. Interval-censored MICs are retained with their lower and upper bounds. For RIF, 5,927 of 8,885 MICs are censored.

**Pre-registration.** `PRE_REGISTRATION.md` fixed the cohort, folds, metrics, power rule and the structural gate before any Arm A model was fit. Two amendments were written before their respective full runs and are disclosed as such: `INH_MXF_AMENDMENT.md` (lineage-marker exclusion and undefined-homoplasy rule, both introduced after a smoke test) and `PHYLO_HOMOPLASY_AMENDMENT.md`.

## 4. Baseline ladder B1-B7

Seven baselines of increasing information, all fit with the same fixed XGBoost configuration (except B1, which is the training prevalence):

- **B1** training prevalence.
- **B2** lineage one-hot.
- **B3** WHO-2021 catalogue-variant carrier, restricted to variants observed in the training folds.
- **B4** homoplasy proxy: maximum over carried positions of the number of distinct training sublineages at that position.
- **B5** maximum ESM-2 per-residue intolerance over carried positions.
- **B6** gene x position one-hot, training positions only.
- **B7** fixed union B3 + B4 + B5 + B6 + lineage.

No gene-level "any mutation" feature is used, and four near-universal lineage markers (`gyrA` E21Q/G668D/S95T, `katG` R463L) are excluded from the position-based inputs.

**Fold-mean AUROC:**

| Drug | B3 | B4 | B5 | B6 | B7 |
|---|---|---|---|---|---|
| RIF | 0.941 | 0.960 | 0.960 | 0.956 | **0.967** |
| INH | 0.856 | 0.937 | 0.930 | 0.870 | **0.930** |
| MXF | 0.876 | 0.908 | 0.807 | 0.900 | **0.912** |

**B7 per fold:** RIF 0.948 / 0.978 / 0.968 / 0.974; INH 0.911 / 0.951 / 0.950 / 0.910; MXF 0.860 / 0.951 / 0.930 / 0.908 (fold 1 and 3 report-only; powered-only mean 0.930).

Three observations matter for interpretation. First, the WHO catalogue carrier (B3) is the weakest learned baseline on INH (0.856) and MXF (0.876), so catalogue completeness is a real bottleneck, not a solved problem. Second, the homoplasy proxy (B4) is competitive with the full union on RIF: it ties or leads on held-out lineages L1 and L3, which is a warning that a structural or sequence feature which merely re-encodes "hotspot position" will not clear the bar. Third, B7 is not uniformly best; the honest summary is that the union is a strong reference, not a decisive winner over its own components.

Pooled out-of-fold AUROC is reported as secondary only. B1/B2 have constant scores within a fold (AUROC 0.5) yet pooled AUROC departs from 0.5 because fold prevalences differ; that is Simpson's paradox, not skill, and per-fold AUROC is the primary estimand.

## 5. Variant-specific sequence representation (B5v)

The per-residue B5 asks how intolerant a position is, not how damaging a specific substitution is. We therefore scored each observed substitution with ESM-2 650M using the masked-marginal log-likelihood ratio

  LLR = log P(mutant | context, position masked) - log P(wild type | context, position masked),

with one forward pass per unique position and a wild-type guard against the H37Rv translation (variants whose reference residue does not match are skipped, not mis-scored). The resulting feature, B5v, is the maximum disruption (-LLR) over carried substitutions.

**Coverage.** `rpoB` 1,141 variants scored; `katG` 836 cohort variants (822 scored); `gyrA` 450/450; `gyrB` 374/374; `inhA` 129/129.

**Standalone (fold-mean AUROC):**

| Drug | B5 (per-residue) | B5v (variant-specific) |
|---|---|---|
| RIF | 0.960 | **0.966** |
| INH | 0.930 | 0.927 |
| MXF | 0.898 | 0.907 |

**In the full union.** Replacing B5 with B5v inside B7 gives, on RIF, B7 old 0.9667 vs B7v 0.9673 (paired delta +0.0006; significant only on L4, +0.0020, p=0.001). INH is a wash (+0.001). MXF improves by +0.017, significant only on L4 (+0.032).

The honest reading: variant-specific ESM-2 is a genuine improvement of the *sequence representation* on RIF, and a modest L4-driven one on MXF, but it does not change the combined model's headline. It is reported as a feature refinement, not a new result. We also note a methodological trap: without the lineage-marker exclusion applied to both features, the comparison is confounded and produces spuriously huge deltas (an early version of this analysis showed +0.41 AUROC before the confound was removed).

## 6. Interval-censored MIC estimation and matched null

Rank correlation against log2 MIC midpoints discards the information in interval censoring. We therefore computed, on the frozen B7 scores:

- **Censored concordance C.** A pair is comparable only when one isolate's upper MIC bound is below the other's lower bound; C is the concordant fraction among comparable pairs (ties count 0.5).
- **Interval-censored regression.** log2 MIC* = alpha_fold + beta x score + N(0, sigma^2), with each isolate contributing its [lower, upper] interval, fitted by maximum likelihood. We report beta, a subject-bootstrap 95% CI, and a likelihood-ratio p-value against beta = 0.
- **Matched null.** Scores are permuted within strata of lineage x mutation-count decile, 200 permutations. p = (1 + #{null >= observed}) / (1 + 200).

| Drug | n | midpoint rho | censored C | beta [95% CI] | matched-null p |
|---|---|---|---|---|---|
| RIF | 8,885 | 0.746 | **0.785** | +7.88 [7.74, 8.25] | 0.005 |
| INH | 9,448 | 0.736 | **0.750** | +7.57 [7.45, 7.74] | 0.005 |
| MXF (L2/L4) | 5,809 | 0.329 | **0.598** | +7.38 [7.14, 7.60] | 0.005 |

Two points deserve emphasis. The censored estimates exceed midpoint correlation, most dramatically for MXF (0.598 vs 0.329), so the midpoint-only analysis understated interval-aware rank agreement. And the matched null is not a naive shuffle: it already reaches C = 0.745 for RIF from lineage and mutation burden alone, yet the observed score exceeds all 200 draws. The p-value is at the permutation floor, so it means "at least as extreme as every draw", not a precise p; and the null matches on lineage x count deciles, not full phylogenetic structure. MXF spans two folds only.

## 7. Cross-drug and gene-agnostic transfer

**Within-`rpoB` RIF -> RFB.** We trained the B7 union on RIF labels in the training folds and evaluated it on held-out rifabutin (RFB) labels, comparing against an RFB-trained model on the same fold:

| Fold | RFB R/S | transfer AUROC | native AUROC | delta |
|---|---|---|---|---|
| L1 | 89/454 | 0.943 | 0.944 | -0.001 |
| L2 | 1602/1913 | 0.977 | 0.975 | +0.001 |
| L3 | 306/484 | 0.950 | 0.959 | -0.009 |
| L4 | 1184/3932 | 0.961 | 0.964 | -0.003 |

Fold-mean transfer 0.958 vs native 0.961. Transfer is essentially lossless, consistent with shared rifamycin determinants in `rpoB`; the largest drop is on L3.

**Gene-agnostic S3 (descriptive).** Variant-level labels for variants assigned to held-out genes, with gene identity removed from the features (position, promoter flag, variant LLR where scored, and an LLR-availability flag): 354 training variants (326 R) and 31 held-out variants (18 R) from `gyrA`/`gyrB`, logistic model, held-out AUROC 0.859. We report this as exploratory only: the held-out pool is tiny, the training labels are 92% resistant, and only two fluoroquinolone genes are represented. It is consistent with transfer, not evidence of it.

## 8. Pre-registered negatives

We report failures with the same prominence as positives.

- **Structural encoder (Stage 0.5).** A structural scoring approach was tested on six fixed ProteinGym assays against ESM-2 masked marginals before entering the TB arm. Mean delta rho was +0.0115 with 95% CI [-0.0996, +0.1345], positive on 3/6 assays, and significantly harmful on BLAT, AMIE and CCR5. The gate failed all three criteria and the structural arm (B8) was dropped. No assay was dropped and no metric changed after the fact.
- **Phylogenetic homoplasy subset.** A 74-isolate subset was SNP-called locally (bwa/bcftools, haploid), and NJ plus Fitch origin counts were computed on 8,154 biallelic sites (mean 1.31 origins; 89.5% single-origin). Univariate RIF discrimination was 0.483 for the sublineage proxy and 0.539 for origins on 29 R / 30 S. This validates the pipeline mechanics only; it is not evidence for or against phylogenetic homoplasy, and full-cohort origin counts would require cluster-scale read reprocessing.
- **Pyrazinamide.** `pncA` is deferred: the local cohort has no PZA MIC data, and the public TB source requires a data access request that was not completed.

## 9. Limitations

- **Censoring.** The interval-censored estimator handles the MIC intervals, but the matched null is not phylogenetically matched, and p-values sit at the 200-permutation floor.
- **Power.** MXF L1/L3 are report-only; several conclusions are two-fold statements.
- **Homoplasy proxy.** B4 uses sublineage labels, which are UNASSIGNED for most isolates, so it is a coarse proxy rather than a phylogenetic estimate.
- **Cohort.** Phenotypes are CRyPTIC, HIGH quality only; results may not transfer to other testing standards or to low-resource settings.
- **Baselines, not a predictor.** This paper establishes a leak-controlled floor and statistics; it does not claim a deployable clinical model.

## 10. Conclusion

Under a lineage-held-out, subject-grouped design, a fixed union of catalogue, homoplasy, ESM-2 and position features reaches fold-mean AUROC 0.967 for RIF, 0.930 for INH, and 0.930 on powered MXF folds. Variant-specific ESM-2 improves the standalone sequence feature but not the combined model. Interval-censored statistics recover rank signal that midpoint correlation discards, and both exceed a lineage- and burden-matched null. Within-`rpoB` transfer from RIF to rifabutin is nearly lossless. The structural arm failed its pre-registered gate and was dropped. We take the methodological lesson as the main one: with clonal genomes and strong lineage structure, the baseline and the null matter as much as the model.

## 11. Reproducibility appendix

**Frozen artifacts.** `analysis/results/FROZEN_RESULTS.md` lists every source table with its SHA-256. Splits: `splits/tb_v1/` (commit `5edec1f8`). Protocol: `PRE_REGISTRATION.md` (SHA-256 `fa1badd8...`).

**Scripts** (in order):

| Script | Purpose |
|---|---|
| `50_rif_baselines.py`, `52_inh_mxf_baselines.py` | B1-B7 harnesses (RIF; INH/MXF) |
| `93_variant_esm2.py` | Variant-specific ESM-2 LLR |
| `94_b5v_eval.py`, `95_union_swap.py`, `96_b5v_eval_multi.py` | B5v evaluation |
| `97_censored_mic_matched_null.py` | Interval-censored MIC and matched null |
| `98_transfer_checks.py` | RIF -> RFB and gene-agnostic S3 |
| `99_freeze_summary.py` | Frozen results table |

**Attribution.** CRyPTIC phenotype and variant data; WHO mutation catalogue; Meta ESM-2 (via HuggingFace); XGBoost, scikit-learn, Biopython, RDKit as external libraries. Analysis code is ours.

## 12. Figures and legends

Generated by `scripts/100_tb_figures.py` from the frozen tables; files in
`submission/figures/` (PNG and PDF).

**Figure 1. Design of the leak-controlled evaluation.** (A) Cohort sizes for
RIF, INH and MXF, and the lineage-held-out fold design: four folds, each
holding out one major lineage, with subject grouping and HIGH-quality
phenotypes only; the power rule flags folds with fewer than 50 R or 50 S as
report-only. (B) The baseline ladder B1-B7, from training prevalence through
lineage, WHO catalogue carrier, homoplasy proxy, ESM-2 intolerance, gene x
position, to the fixed union. (C) Variant-specific ESM-2: a position is
masked and the log-likelihood ratio between the mutant and wild-type amino
acid is computed; B5v is the maximum disruption over carried substitutions,
with a wild-type guard against the H37Rv translation. (D) Interval-censored
MIC statistics: each isolate contributes its MIC interval, the concordance
index uses only comparable pairs, and the matched null permutes scores within
lineage x mutation-count strata.

**Figure 2. Quantitative results.** (A) B7 AUROC per held-out lineage for
RIF, INH and MXF; hatched bars are report-only folds (MXF L1, L3). (B)
Fold-mean AUROC of the per-residue B5 versus variant-specific B5v for each
drug, with the difference annotated. (C) Midpoint Spearman correlation versus
interval-censored concordance C for each drug, with the matched-null mean C
marked; the censored estimate recovers rank agreement lost to interval
censoring, most visibly for MXF. (D) Within-`rpoB` transfer from RIF to
rifabutin: AUROC on held-out RFB labels for a RIF-trained versus an
RFB-trained model, with the paired difference annotated.

**Figure 3. Findings and negatives.** (A) Forest plot of the paired AUROC
difference between the full union with B5v versus B5 (B7v - B7), 95% subject-
cluster bootstrap intervals, per drug and fold. (B) Stage 0.5 per-assay
difference in Spearman rho between the structural extractor and ESM-2;
the pre-registered gate failed and the structural arm was dropped. (C) The
n=74 homoplasy subset: univariate AUROC of the sublineage proxy versus
phylogenetic origin counts, reported as a mechanics check only. (D) Frozen
headline numbers from `analysis/results/FROZEN_RESULTS.md`.
