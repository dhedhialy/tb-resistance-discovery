# Revised abstract and introduction (v2)

Working thesis: **ESM-2 recognizes *where* in a drug target resistance arises, but
not *which substitution*, or *how strongly*.** Standard benchmarks cannot show
this because nearly all held-out resistance involves variants already seen in
training.

Title options:
1. *What a protein language model knows about tuberculosis drug resistance, and what it doesn't*
2. *Language models find the hotspot, not the mutation: a lineage-held-out test in M. tuberculosis*

---

## Abstract (draft)

**Why it matters.** Tuberculosis remains a leading cause of death from a single
infectious agent, and drug-resistant TB is where treatment fails. Genomic tools
can say whether an isolate carries a *known* resistance mutation, but they cannot
say whether a protein language model is adding anything beyond that catalogue,
or where it falls short.

**What I did.** I built a leak-controlled benchmark on the CRyPTIC cohort:
four folds that each hold out one major lineage (L1-L4), subject grouping so no
subject straddles a fold, HIGH-quality phenotypes only, and a protocol frozen
before the baselines in this paper were fit. I separated *where* resistance arises (hotspot) from
*which substitution* causes it (variant), compared language-model scores with
catalogue and evolutionary baselines, stratified by whether a held-out variant
was seen in training, and evaluated MIC agreement with interval-censored
statistics rather than midpoints.

**What I found.** The combined baseline reaches fold-mean AUROC 0.967 for
rifampicin and 0.930 on powered moxifloxacin folds, but the homoplasy proxy
alone ties it on two rifampicin folds, and variant-specific ESM-2 improves the
standalone sequence feature (0.966 vs 0.960) without moving the union
(+0.0006). Interval-censored concordance (tie-aware, pooled across folds; see
footnote) is 0.785 for RIF and 0.598 for MXF
(powered folds), the latter well above its midpoint correlation (0.329), and
both exceed a matched null that already reaches 0.745 for RIF from lineage and
mutation burden alone. Within *rpoB*, rifampicin-trained predictions transfer to
rifabutin almost losslessly (0.958 vs 0.961).

**What it means.** Protein language models locate the hotspot; they do not
reliably resolve which substitution matters or how resistant it is. The
contribution is a leak-controlled floor, a matched null, and a clear statement
of what a language model can and cannot answer for TB resistance.

---

## Introduction (draft)

Tuberculosis is one of the deadliest infectious diseases, and resistance to
first-line drugs is the main threat to treatment. Resistance in
*M. tuberculosis* is concentrated in a modest set of genes: *rpoB* for
rifamycins, *katG*/*inhA* (and the fabG1 promoter) for isoniazid,
*gyrA*/*gyrB* for fluoroquinolones, *pncA* for pyrazinamide.

Catalogues such as the WHO mutation list tell a clinician whether a variant is
already known to cause resistance. They are retrospective by construction. The
open question is whether a protein language model (ESM-2) can do better:
recognize resistance that the catalogue has not yet seen.

That question is easy to answer misleadingly. Three things inflate apparent
performance:

1. **Clonal leakage.** Mtb isolates are near-identical, so random splits place
   effectively the same genome in training and test.
2. **Lineage structure.** Lineage predicts both prevalence and variant content,
   so a model can learn "this is Lineage 2" rather than resistance.
3. **Familiarity.** Nearly all held-out resistance involves variants already
   present in training, so a benchmark can reward memorization.

I addressed each: lineage-held-out folds with subject grouping, a frozen
protocol, a training-fold-only catalogue rule, and an explicit seen/unseen
stratification. On top of that I asked a sharper question: does ESM-2 know
*where* resistance arises, *which* substitution causes it, and *how strong* the
effect is? The answers differ, and the difference is the finding.

**Contributions**

1. A leak-controlled, subject-grouped, lineage-held-out benchmark on 12,287
   phenotyped isolates for three drugs.
2. A baseline ladder (prevalence, lineage, catalogue, homoplasy, ESM-2,
   position, union) that establishes what "good" means before any claim.
3. Variant-specific ESM-2 scoring evaluated honestly: a real standalone gain
   that does not move the combined model.
4. Interval-censored MIC statistics with a lineage- and burden-matched null,
   replacing midpoint correlation.
5. A within-gene cross-drug transfer test (RIF to RFB).
6. Explicit boundaries: a failed pre-registered structural gate, an
   underpowered homoplasy subset, and the fabG1 correction to the isoniazid
   unexplained fraction.

---

## Numbers still to verify before the abstract is final

These come from the mentor's summary but are not yet reproduced by a committed
artifact in this repo, so they are left out of the abstract above:

- zero-shot ESM-2 Spearman +0.75 across 37 *rpoB* variants (vs +0.10 BLOSUM62)
- within-hotspot Spearman +0.11 (CI -0.40 to +0.59, n=20), and L430P
- unseen-variant comparison: variant-specific ESM-2 0.84 vs textbook hotspot rule 0.87
- share of held-out resistance involving novel variants (0.6-4%)
- no-target-gene-variant shares: RIF 2.6%, MXF 5.1%; INH 11.6% (513/4,437), of
  which non-synonymous fabG1 promoter variants explain 323 (285 c-15t),
  leaving 190 (4.3%) -- INH is excluded from the abstract until the fabG1
  amendment rerun (`INH_FABG1_AMENDMENT.md`) is complete
- one-line QRDR rule on MXF: 0.935 (above B7's 0.930)

Also pending for the statistics: a strict within-fold censored C sensitivity
check. The reported C counts score ties as 0.5 and pools comparable pairs
across folds; the midpoint correlation and C measure different things and
should not be compared as if they were one statistic.
