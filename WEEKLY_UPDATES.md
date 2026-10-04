# Weekly Project Updates

---

## 2026-06-22 – Monday

### Topic
EFM: Emergence Forecasting Model for Protein Hotspots — Residue-Level Mutation Forecasting Validated in *Mycobacterium tuberculosis* Drug Resistance (arXiv submission in preparation)

### Problem
• Existing genotype-to-phenotype tools (Mykrobe, Pathogenwatch, WHO catalog) score mutations only after they have been observed in clinical isolates, leaving genomic surveillance structurally unable to anticipate resistance mechanisms before they are first detected in patients.
• Resistance mutation discovery is framed as classification over previously observed variants rather than ranking over all biologically accessible mutations, meaning the question "which mutations are likely to emerge next?" remains unanswered.
• Current approaches rely on single-source signals (conservation, structure, or population data alone), missing the composite signal from homoplasy, structural vulnerability, functional constraint, and mechanistic drug proximity.
• Evaluating rare-candidate models is methodologically difficult: accuracy and F1 are actively misleading at <1% positive prevalence, and no standard framework existed for prospective validation of unobserved mutations.
• No existing system provides both a ranked watchlist of forecast-only mutations and an orthogonal structural biophysics validation step, meaning literature-novel candidates like gyrB Q538L would be systematically overlooked.

### Solution

#### Model Architecture
• Designed a staged, residue-level classifier (the Emergence Forecasting Model) integrating population homoplasy, AlphaFold-derived structural features, ESM-2 mutation-intolerance scores, and self-excluded drug-binding pocket proximity.
• Employs a gradient-boosted tree ensemble (XGBoost) with Platt-style probability calibration, trained on 6,600 residues across 13 *Mycobacterium tuberculosis* resistance genes against 21 WHO-catalogued positive hotspot residues (33 known mutations).
• Implements explicit two-level factorization of emergence probability: P(emergence) = P(hotspot | residue, features) × P(mutation | residue, biochemistry), enabling SNV-level mutation enumeration from a search space of 44,016 possible substitutions.
• Hyperparameters selected via 5-fold CV grid search (200 trees, max_depth 4, lr 0.1, subsample 0.8, scale_pos_weight 50 for ~200:1 class imbalance).

#### Evaluation Framework
• Primary metrics: AUPRC, precision–recall curves, and top-K recall (accuracy and F1 explicitly deprecated as actively misleading at <1% prevalence).
• Stratified 5-fold cross-validation with class-weighted training.
• Baseline comparison against 6 alternative classifiers (LogisticRegression, RandomForest, GradientBoosting, SVM, MLP, ElasticNet) on identical feature sets and folds.
• Leave-one-gene-out generalization experiment across 7 evaluable genes.

#### Prospective Validation Pipeline
• Developed a five-tier CRyPTIC concordance system cross-referencing all 305 watchlist mutations against 12,287 clinical isolates.
• Tier 0: known WHO catalog; Tier 1: FDR-significant enrichment (Fisher's exact + Benjamini–Hochberg); Tier 2: enriched but underpowered; Tier 3: observed without phenotype data; Tier 4: forecast-only (zero carriers).
• Orthogonal AutoDock Vina docking validation with categorical ΔΔG assignment (WEAK <0.1, MODERATE 0.1–0.2, STRONG ≥0.2 kcal/mol).
• Fresh redocked wild-type baseline per gene to avoid stale-baseline artifacts.

#### Manuscript & Figures (arXiv preparation)
• Wrote complete 518-line standalone LaTeX manuscript with `\graphicspath` for dual repo/arxiv compatibility.
• Generated 10 publication-quality figures (200 DPI PNG):
  - **Figure 1**: EFM pipeline workflow — 5-stage diagram from input data through clinical validation
  - **Figure 2**: Stage progression bar chart + feature importance
  - **Figure 3**: CV performance — per-fold AUROC/AUPRC dot plots, stage ablation, Top-K recall, LOO validation, performance summary table
  - **Figure 4**: XGBoost gain feature importance + per-feature dependence plots
  - **Figure 5**: Hotspot probability map across all 13 genes
  - **Figure 6**: Novel hotspots — tier distribution, top forecast-only candidates, validation cascade, gyrB Q538L structure
  - **Figure 7**: AutoDock Vina ΔΔG per mutation (rpoB, gyrA, Tier-4 candidates)
  - **Figure 8**: Ablation study + leave-one-gene-out
  - **Figure 9**: Prospective forecasting timeline
  - **Figure_gyrB_Q538L**: PyMOL structural validation (1.5 MB render)
• All figures placed with `[!htbp]` and `width=\textwidth` for arxiv standards.

#### Scientific Audit & Co-author Review Cycle
• Conducted full audit identifying 11 issues requiring correction before author review.
• Fixed: ΔΔG threshold from indefensible ±0.15 to 3-level categorical; SHAP-style → per-feature dependence plots; LOO generalization corrected from false "11/13 above 0.8" to accurate "3/7 evaluable above 0.8"; Stage 0 AUPRC reported with random-baseline footnote; baseline comparison added; negative control section added; CRyPTIC non-significant analysis added; expanded genome count (1,037) and k-mer parameters.
• Addressed co-author feedback: redesigned Figure 1 (3 bullets per box, bottom banner metrics), completely rebuilt Figure 3 (removed fake simulated ROC/PR/calibration curves, replaced with real dot plots and summary table), clarified homoplasy computation ("k-mer voting alignment" → explicit exact-string-matching description with per-codon allele tallying).
• Added MRSA and Alzheimer's disease as planned extension targets in Discussion and Conclusion, tied to addressing negative-control and label-sparsity limitations.
• Added 5 citations (Casali 2014, Manson 2017, Hazbón 2006, Ioerger 2010, Phelan 2016).
• Added CC BY 4.0 license, corresponding author email, and GitHub repo URL to title page for arXiv.
• Structural validation passes: all 522 braces balanced, 25 begin/end pairs matched, all 50 citations resolve to bibliography entries, all 13 figure/table labels resolve correctly.

#### Key Results Achieved
• Stage 2 model: AUROC 0.971, AUPRC 0.560 (92× random), all 32/32 hotspots in Top 50 ranks.
• Top 3 features: homoplasy allele diversity (0.269), drug proximity (0.158), homoplasy count (0.149) — >50% of total gain.
• 305 mutation watchlist generated; 117 observed in CRyPTIC, 24 FDR-confirmed (Tier 1).
• gyrB Q538L: lead novel candidate — 0 carriers in 12,287 CRyPTIC isolates, ΔΔG +0.737 (STRONG), 1.34 Å from moxifloxacin pocket, literature-novel in *M. tuberculosis*.
• 10/32 Tier-4 candidates Vina-validated: 2 STRONG (rpoB L452R ΔΔG 1.045, P483R 1.254), 9 MODERATE, 9 WEAK, 10 NONE.

### Impact
• First framework that prospectively ranks unseen mutations by likelihood of future clinical emergence, shifting from retrospective cataloging to anticipatory surveillance.
• 24 independently FDR-confirmed mutations and orthogonal structural validation of a literature-novel candidate establish the first prospective validation framework for computational resistance forecasting.
• Multi-stage, multi-feature architecture is gene-agnostic and extensible to MRSA, Alzheimer's disease, and other domains where population-genomic data and structural resources are available.
• Manuscript and all 10 figures prepared for arXiv submission under CC BY 4.0; full pipeline code released at `github.com/DHEDHiAly/tb-resistance-discovery`.

### Figure Placement Guide

**[Figure: EFM Pipeline Overview]**
*Place here: Manuscript Figure 1 (EFM 5-stage pipeline)*
> Screenshot of the pipeline diagram showing Input Data → Feature Engineering → XGBoost Model → Mutation Scoring → Clinical Validation with 3 bullets per box and bottom banner of key metrics.

**[Figure: Stage Progression]**
*Place here: Manuscript Figure 2 (stage ablation bar chart + feature importance)*
> Panel A: Grouped bar chart comparing Stage 0/1/2 across AUROC, AUPRC, Top-20 recall. Panel B: Horizontal bar chart of all 18 XGBoost feature importances.

**[Figure: Cross-Validation Performance]**
*Place here: Manuscript Figure 3 (CV panel)*
> 2×3 grid: AUROC dot plot with per-fold points and mean ± SD, AUPRC dot plot with random baseline, stage ablation grouped bars, Top-K recall curve with percentage labels, LOO bar chart color-coded by performance, performance summary table card.

**[Figure: Feature Importance + Dependence]**
*Place here: Manuscript Figure 4*
> XGBoost gain bar chart (left) with per-feature dependence plots for ESM-2 intolerance, drug proximity, homoplasy alleles, and inner distance.

**[Figure: Hotspot Probability Map]**
*Place here: Manuscript Figure 5*
> Per-gene probability track showing hotspot scores across all residues with known hotspots highlighted in red.

**[Figure: Novel Hotspot Discovery]**
*Place here: Manuscript Figure 6*
> 2×3 layout: Tier distribution waterfall bar chart (top, full-width), top Tier-4 candidates table (bottom-left), validation cascade flow (bottom-center), gyrB Q538L protein diagram (bottom-right).

**[Figure: Docking Validation]**
*Place here: Manuscript Figure 7*
> Per-mutation ΔΔG bar chart for rpoB, gyrA, and Tier-4 candidates with complete docking results table.

**[Figure: Ablation + Generalization]**
*Place here: Manuscript Figure 8*
> Panel A: Sequential feature-group removal bar chart. Panel B: Leave-one-gene-out AUROC bar chart across 7 evaluable genes.

**[Figure: Forecasting Timeline]**
*Place here: Manuscript Figure 9*
> Prospective forecasting workflow diagram from training data through watchlist to surveillance targets.

**[Figure: gyrB Q538L Structure]**
*Place here: Manuscript Figure_gyrB_Q538L*
> PyMOL visualization showing residue 538 (magenta sticks) 1.34 Å from moxifloxacin pocket (blue surface), with ΔΔG comparison inset.
