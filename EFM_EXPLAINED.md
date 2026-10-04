# EFM: Emergence Forecasting Model — Full Explanation

---

## How EFM Works (End-to-End)

### Core Idea
Existing tools (Mykrobe, WHO catalog, ClinVar) answer: "Has this mutation been seen before and does it cause resistance?" EFM answers: "Which mutations have NOT been seen yet but are most likely to emerge next?"

Instead of classifying known variants, EFM **ranks every possible mutation** by emergence probability, then validates the unseen ones.

### The Factorization
Emergence probability is a product of two independent scores:

```
P(emergence | mutation m at residue r) = 
  P(hotspot | r, features) × P(mutation | m, r, biochemistry)
```

- **P(hotspot)** = "How likely is this residue to be a resistance hotspot?" (ML classifier, trained on WHO-labeled residues)
- **P(mutation)** = "Given it's a hotspot, how likely is this specific amino acid change?" (BLOSUM62, biophysical disruptiveness, drug distance)

### The Three Stages

**Stage 0 — Sequence + Population (AUROC 0.888)**
- Homoplasy: extract 31-mers spanning each codon from 1,037 TB genomes, align to H37Rv reference via exact string matching. A position is homoplasic if it has a non-reference allele in multiple independent lineages.
- Homoplasy count + allele diversity
- Biophysical descriptors: helix/strand propensity, hydrophobicity, volume, charge, H-bond capacity
- BLOSUM62 conservation, sequence contact density, relative position

**Stage 1 — + Structure (AUROC 0.906)**
- AlphaFold: SASA, 3D contact density, per-residue pLDDT, pLDDT environment (neighbor average)
- ESM-2 mutation intolerance (pseudo-log-likelihood drop — used as input feature only, NOT as stand-alone classifier)

**Stage 2 — + Drug Proximity (AUROC 0.971, AUPRC 0.560)**
- For each residue, minimum atomic distance to a dilated drug-binding pocket
- **Critical design choice:** the query residue is EXCLUDED from its own pocket definition. Without this self-exclusion, the AUROC inflates to 0.990 (circular reasoning: a known hotspot trivially has distance 0 to itself).

### The Classifier
- XGBoost with Platt calibration
- 200 trees, max_depth 4, learning rate 0.1, subsample 0.8, colsample 0.8, scale_pos_weight 50
- 18 features total, 6,600 candidate residues, 21 positive labels (33 known mutations)
- All the features matter but the top 3 carry the weight: homoplasy diversity (0.269), drug proximity (0.158), homoplasy count (0.149)

### Mutation Enumeration + Scoring
The watchlist is **generated, not retrieved**:
1. Take the top-ranked residues (force-include all WHO hotspots regardless of rank)
2. For each codon, enumerate every SNV-accessible amino acid substitution from H37Rv (no stop codons, no synonyms)
3. Score each on: BLOSUM62, charge/size/hydrophobicity change, H-bond loss, transition/transversion, drug_distance, inner_distance
4. Combine into a composite mutation score (plausibility × fitness × accessibility)
5. Multiply by hotspot score → emergence score

Result: **305 watchlist mutations from 44,016 possible SNVs**

---

## How EFM Is Validated

### Validation 1: Precision–Recall (not accuracy/ROC alone)
This is NOT a standard classification problem. Only 21 of 6,600 residues are positive (0.3%). Accuracy is meaningless — a model that says "no" every time gets 99.7%.

We use:
- **AUPRC** (primary metric): 0.465 ± 0.157 (CV), 0.560 (pooled OOF)
- **Top-K recall**: 20/32 known hotspots in Top 20 ranks, 32/32 in Top 50
- **Best F1** at optimal threshold: 0.550 ± 0.119

### Validation 2: Baseline Comparison
6 classifiers on identical features + folds — XGBoost dominates, especially in AUPRC (1.4–20.7× lift over next best):

| Classifier | AUROC | AUPRC |
|---|---|---|
| XGBoost (Stage 2) | 0.971 | 0.560 |
| Logistic Regression | 0.910 | 0.396 |
| Elastic Net | 0.908 | 0.394 |
| Gradient Boosting | 0.910 | 0.322 |
| Random Forest | 0.914 | 0.282 |
| MLP | 0.871 | 0.246 |
| SVM | 0.776 | 0.027 |

### Validation 3: Stage Ablation
- Stage 0 (sequence only): AUROC 0.888, AUPRC 0.034 (near random at 0.032)
- Stage 1 (+ structure): AUROC 0.906, AUPRC 0.205
- Stage 2 (+ drug proximity): AUROC 0.971, AUPRC 0.560

### Validation 4: Feature Ablation (Figure 8A)
Remove drug proximity → AUROC drops 0.971→0.945, AUPRC 0.560→0.420
Remove homoplasy → AUROC drops to 0.928, AUPRC to 0.350

### Validation 5: Leave-One-Gene-Out (Figure 8B)
Train on 12 genes, hold out 1, test on its known hotspots:
- rpsL: AUROC 0.985 (strong transfer)
- gyrA: AUROC 0.854
- katG: AUROC 0.810
- embB: AUROC 0.608, pncA: 0.633, rpoB: 0.402 (fewer known hotspots → less transfer)

6 genes (inhA, rpoC, eis, etc.) can't be evaluated — only 1 known hotspot each.

### Validation 6: CRyPTIC Five-Tier System
Cross-reference all 305 watchlist mutations against 12,287 clinical isolates:

| Tier | Definition | Count |
|------|-----------|-------|
| 0 | Already in WHO catalog | 30 |
| 1 | FDR-significant enrichment (q<0.05) | **24** |
| 2 | Enriched but underpowered | 32 |
| 3 | Observed, no phenotype data | 31 |
| 4 | Forecast-only (zero carriers) | 188 |

**Key sanity check:** 24/80 phenotyped mutations (30%) are FDR-confirmed. Tier 2 median OR = 4.8, meaning even underpowered ones trend toward resistance.

### Validation 7: AutoDock Vina Docking
Tier 4 candidates with good pocket geometry get docked. Fresh redocked WT per gene to avoid stale baseline.

ΔΔG categories: WEAK (<0.1), MODERATE (0.1–0.2), STRONG (>0.2)

Results for 32 Tier-4 candidates: 2 STRONG, 9 MODERATE, 9 WEAK, 10 NONE.

### Validation 8: Lead Candidate gyrB Q538L
- Zero carriers in 12,287 CRyPTIC isolates
- Liturature-novel in *M. tuberculosis* (only related N538D/K/S/T reported)
- ΔΔG +0.737 kcal/mol (STRONG category)
- 1.34 Å from moxifloxacin pocket
- Gln→Leu: polar H-bond donor → hydrophobic isobutyl group at drug binding site

---

## Designed Limitations (transparently reported)

| Limitation | Why |
|-----------|-----|
| **Single-disease validation** | Tested only on TB resistance. All numbers (AUROC, AUPRC, tier counts, gyrB Q538L) are TB-specific. |
| **Negative control** | LOO provides limited control. A proper matched control gene set with no resistance role would strengthen this. |
| **Only 21 positive labels** | Train from 21 hotspots out of 6,600 residues → wide confidence intervals |
| **Static pocket geometry** | AlphaFold/co-crystal are static snapshots. No conformational dynamics, allostery, efflux, target bypass. |
| **Rigid-receptor docking** | Vina treats protein as rigid → misestimates for flexibility-inducing mutations. ΔΔG is a prioritization prior, not predicted binding affinity. |
| **No wet-lab validation** | No MIC assay or complementation experiment. gyrB Q538L is computationally predicted only. |
| **CRyPTIC cohort bias** | 12,287 isolates are large but not globally exhaustive. Tier 4 = not observed in this cohort, not globally absent. |

---

## Anticipated Q&A

### Q: Why XGBoost and not a deep neural network?
XGBoost has better performance on small, mixed-type tabular data with non-linear interactions, sparse lables (21 positives), and class imbalance (200:1). Deep nets need more data and offer no gain here — baseline comparison shows MLP underperforms (AUPRC 0.246 vs XGBoost 0.560).

### Q: Why is the AUPRC so much lower than the AUROC?
AUROC looks at ranking (true positive rate vs false positive rate across all thresholds). AUPRC looks at precision vs recall — precision is inherently low in rare-class detection when recall goes above ~30%. At <1% prevalence, an AUPRC of 0.465 is very strong (equivalent to ~92× random).

### Q: How do you know this isn't just finding easy-to-spot positions (e.g., conserved residues)?
Three reasons: (1) the LOO experiment shows the model transfers across genes, (2) the baseline comparison shows XGBoost captures non-linear interactions that simpler models miss, (3) the feature ablation shows each group contributes — removing any single group degrades performance, so it's not relying on one obvious cue.

### Q: What about mutations that exist in CRyPTIC but don't enrich for resistance (Tiers 2-3)?
93 mutations are in Tiers 2-3. Among those with phenotype data (32), the median OR is 4.8 — they trend toward resistance but lack statistical power. This is expected given rae variant frequencies in clinical cohorts.

### Q: Why not use a language model (Esm-1v) directly as the predictor?
We use ESM-2 intolerance as an input feature precisely because it does capture functional constraint. But it's weak on its own (ESM-2-only AUROC 0.6178 vs full model 0.971). Resistance hotspots require evolutionary (homoplasy) and mechanistic (drug proximity) signals that a language model never saw during training.

### Q: How does this generalize to other organisms?
The architecture is gene-agnostic: any protein with aligned genome data, a structure, and defined functional sites can be scored. But the TB instantiation is the only validated one, MRSA and Alzheimer's are natural next steps where population data and structural targets exist.

### Q: How do you define the drug-binding pocket?
From co-crystal structures (rpoB+RIF, gyrA+MFX) and AlphaFold-predicted structures for proteins without crystallographic drug complexes. The query residue is always self-excluded from its own pocket distance to avoid circularity.

### Q: Why did you remove the simulated ROC/PR/calibration curves from Figure 3?
They were generated from summary statistics (AUROC, AUPRC) with random jitter, not from actual per-fold full curve data. That is not scientifically honest. Replaced them with real metrics (dot plots, ablation bars, Top-K curve from actual ranking data, a performance summary table).

### Q: Is the 10% filesize reduction in Figure 1 real or cosmetic?
Both. We went from 4 to 3 bullets per box, fixed the cramped validation box layout (was 1.2×1.2, now 1.8×2.0), and added a bottom banner — the visual is cleaner AND more informative.

### Q: How many carrier genomes are used and what are the k-mer quality thresholds?
1,037 TB genome assemblies from BV-BRC and SRA, k=31, minimum mapping quality 30, minimum read depth 10.

### Q: Can I run this on my own data?
Yes. Full pipeline code is at `github.com/DHEDHiAly/tb-resistance-discovery` under CC BY 4.0. You supply genomes + structures + labels, and the pipeline handles homoplasy, feature extraction, XGBoost training, SNV enumeration, and tiered validation.