# Impact Statement

*For the Davidson Fellows application — EFM, tuberculosis drug resistance.*

## One-sentence impact

I built a model that ranks which drug-resistance mutations in tuberculosis are most likely to emerge next, and I audited it honestly enough that a public-health user can trust exactly where it works and where it does not.

## Why a stranger should care

Tuberculosis kills more people each year than any other single infectious agent, and drug-resistant TB is the part that treatment programmes cannot afford to get wrong. Today's genomic tools are **retrospective**: they recognise a resistance mutation after a patient already carries it. Surveillance therefore always lags the disease. A ranked, calibrated list of *plausible next mutations* changes the posture from "count what happened" to "watch what is likely" — which is what a test-then-watch system (new drugs, faster sequencing) actually needs.

## The three things a Davidson reviewer weighs

### 1. Impact
- **Direct:** prioritises which residues and substitutions are worth experimental or surveillance attention, so scarce wet-lab and sequencing effort is spent where the model says the odds are highest.
- **Critical honesty:** I report that the model's skill over a *matched* null is not yet significant (p=0.0995) and that docking does not separate resistant from control substitutions (AUROC 0.500). A tool that knows its own boundary is more useful than one that overclaims.
- **Transferable:** the architecture needs only population variation, a structure source, and a notion of functional site. It is not TB-specific.

### 2. Rigor
- **Pre-registered protocol** written and committed *before* the final numbers, fixing metric, folds, baselines, and success criteria.
- **Grouped cross-validation** so neighbouring residues cannot leak between train and test.
- **Matched null**, not just a label shuffle.
- **Contamination check** (homoplasy genomes overlap the validation cohort by 41.9% — reported, not buried).
- **Docking calibration** with matched controls, which failed, and is reported as failed.
- **Reproducible tooling:** the audited numbers are frozen into a checksummed evidence bundle and printed in every report by the open-source `tbrank` tool.

### 3. Completeness
- End-to-end pipeline: data acquisition → features → model → mutation enumeration → clinical cross-reference → docking → packaging as a tool.
- A concrete, falsifiable lead (*gyrB* Q538L) with an explicit experimental test.
- An honest limitations section and a concrete next-step plan (gyrase numbering, matched negative-control genes, temporal holdout).

## What is genuinely mine vs. what is incremental

The *idea* of convergent-evolution signal and the *tools* (AlphaFold, ESM-2, XGBoost, CRyPTIC) are others' work. Mine is the combination and, more importantly, the **evaluation discipline**: framing resistance discovery as ranking, pre-registering the test, and reporting the boundary where the model stops being trustworthy. The honest negative result is part of the contribution.

## If I had a wet lab (future)

The single highest-value experiment is a MIC assay for *gyrB* Q538L in a fluoroquinolone-susceptible background. Positive → the model's top forecast-only call is real. Negative → the ranking prior is not sufficient, which is equally informative for the field.
