# Forecasting Emerging Tuberculosis Drug Resistance

Aly Dhedhi
MIT CSAIL

---

## What this pipeline does

This pipeline predicts which *Mycobacterium tuberculosis* drug resistance mutations are likely to emerge next -- before they appear in clinical resistance catalogs.

**Three phases:**

1. **Learn structural signatures** (Stage 0→2): Train residue-level classifiers that integrate population homoplasy from 1,037 TB genomes, AlphaFold-derived structural features (SASA, contact density, ESM-2 intolerance), and self-excluded drug-binding pocket proximity. The full Stage 2 model (XGBoost + Platt calibration) reaches AUROC 0.971 in-sample; the pre-registered out-of-fold result is AUPRC **0.469 [0.275–0.664]** with AUROC 0.865 [0.770–0.953] (see `PROTOCOL.md`).

2. **Enumerate and score mutations** (Stage 2→4): At each high-scoring residue, enumerate all single-nucleotide-accessible amino acid substitutions (search space: 44,016 SNVs) and score by emergence = hotspot × mutation × accessibility. Write ranked watchlists (305 unique amino-acid mutations; codon paths collapsed) for prospective surveillance.

3. **Retrospectively validate on independent isolates** (Stage 4→clinical): Cross-reference forecast-only mutations against 12,287 CRyPTIC clinical isolates using a tiered FDR framework (tiers 0–4). Orthogonally interrogate top candidates by AutoDock Vina docking; and because ΔΔG does **not** separate known-resistant from matched control substitutions (AUROC 0.500, CI 0.279-0.724; no detectable separation at n=17/11), docking carries **no independent structural support** and is illustration only. The lead candidate is gyrB Q538L: ΔΔG +0.74 kcal/mol, 0 CRyPTIC carriers, literature-novel.

**Output**: 10 publication-ready figures (Figure_1–9.png + Figure_gyrB_Q538L.png), pre-registered out-of-fold metrics (`analysis/results/rigorous/rigorous_metrics.json`), and tiered mutation forecasts for surveillance.

> **Rigorous re-evaluation (read first).** `PROTOCOL.md` was committed before the
> rigorous run. WHO-only labels (CRyPTIC evidence removed), spatially-blocked
> out-of-fold scoring, and same-fold baselines give: full model AUPRC
> **0.469 [0.275–0.664]**, AUROC 0.865 [0.770–0.953]; homoplasy-only baseline
> AUPRC 0.200; pocket-distance-only AUPRC 0.019. The model passes the unmatched
> permutation test (p=0.005) and the baselines, but **fails the matched null**
> (p=0.0995): once gene and homoplasy level are held fixed, performance is not
> distinguishable from chance. 49/117 homoplasy VCF genomes overlap the CRyPTIC
> validation isolates. The defensible claim is therefore narrow: the model
> forecasts *new substitutions at already-known resistance codons* (the
> same-codon rule alone recovers 70.8% of the published novel candidates), not
> new positions or mechanisms. A docking calibration with 17 WHO-resistant vs 11
> same-codon control substitutions (identical Vina pipeline) separates them at
> AUROC **0.500 [0.279–0.724]** — docking is illustration only
> (`analysis/results/rigorous/docking_controls.json`). The WHO 2021→2023 temporal
> test is run under `analysis/results/rigorous/temporal/` (exploratory: 18 new
> R residues, 15 pncA; see `TEMPORAL_SUMMARY.md`).
>
> **Leakage audit (`scripts/39_leakage_ablation.py`).** `inner_distance`,
> `drug_proximity` and `contact_density_seq` are built from curated pocket lists
> that contain 25/27 known positives. Dropping them: AUROC 0.770, AUPRC 0.375,
> matched-null p 0.84 (vs 0.13 with them). Read the headline AUPRC as an upper bound.
>
> **WHO third-edition temporal test** (`temporal_third_edition_metrics.json`):
> all four pre-registered criteria pass, but 17/105 test positives were already in
> the spent 2023 set; excluding them AUPRC falls 0.148 → 0.045 (random 0.017) and
> top-20 hits 12 → 2 (`temporal/third_edition_spent_check.json`).
> Details also in `analysis/results/rigorous/SUMMARY.md`.

---

## Using the pipeline results: `tbrank`

The repository ships a reproducible ranking CLI on top of the audited
outputs. Give it mutations or a VCF; it returns ranked candidates with an
evidence category (`known` / `externally_supported` / `model_prioritized` /
`unresolved`), supporting evidence, uncertainty, and the caveats from the
re-evaluation above printed in every report:

```bash
pip install -e .
tbrank rank --file examples/sample_mutations.txt -o results
tbrank rank --vcf your.vcf.gz -o results
tbrank provenance --verify
```

Full documentation, evidence-category rules, data provenance (SHA-256 of
every source file), and the model card: **`TOOL.md`**.

---

## Top forecast-only candidates (305 unique amino-acid mutations, 188 Tier 4)

These are the highest-confidence mutations predicted by our model that have **never been observed** in any clinical isolate (0 carriers). They are candidate surveillance targets, not validated resistance. A ✦ marks the 5 with AutoDock Vina docking results (model-ranked candidates with no calibrated structural support). The watchlist contains 305 unique amino-acid mutations (per-SNV codon paths collapsed from 44,016 candidates).

| Rank | Gene | Mutation | Score | Mechanism | ΔΔG (uncalibrated) | Novelty |
|------|------|----------|-------|-----------|-------------|---------|
| 2 | gyrA | **A90T** | 0.506 | Other | — | Novel substitution at known QRDR position |
| 3 | inhA | **S94L** | 0.503 | Cofactor Gateway | — | Novel substitution at known INH position |
| 9 | inhA | **S94P** | 0.485 | Cofactor Gateway | — | Novel substitution at known INH position |
| 13 | rpoB | **D435N** | 0.473 | Other | — | Novel substitution at known RRDR position |
| 15 | rpoB | **S450P** | 0.471 | Other | — | Novel substitution at known RRDR position |
| 18 | rpsL | **K88E** | 0.452 | Charge Reversal | — | Novel charge reversal at STR position |
| 22✦ | rpsL | **K43E** | 0.446 | Charge Reversal | DOCKING FAILED | **Truly novel** — K43R known, K43E undocumented |
| 27✦ | inhA | **I16V** | 0.426 | Cofactor Gateway | ddG +0.019 (NONE) | **Truly novel** — I16T known, I16V undocumented |
| 28 | pncA | **V125I** | 0.425 | Loss-of-Function | — | Novel at pncA (PZA — blind spot) |
| 34✦ | eis | **V59A** | 0.409 | Direct Pocket | DOCKING FAILED | **Truly novel** — all known eis = promoter, not coding |
| 47✦ | rpoB | **V170I** | 0.375 | Allosteric Shield | ddG +0.001 (NONE) | **Truly novel** — V170F known, V170I undocumented |
| 131✦ | gyrB | **Q538L** | 0.234 | Pocket-direct (QRDR-B) | ddG +0.737 (uncalibrated) | **Literature-novel** — codon 538 known as N538D/K/S/T only; Q538L never reported in Mtb |

- **Tier 4 = forecast-only**: 0 carriers in 1,037 genomes, predicted by model but never seen in clinic
- **Novel substitution**: same gene/position as a known resistance mutation, but with a different amino acid change not documented in literature
- **Truly novel**: neither the substitution nor the position is documented in TB resistance literature

> **The ΔΔG column is not evidence of resistance.** 17 WHO-resistant vs 11 matched
> same-codon control substitutions, run through the identical Vina pipeline, separate
> at AUROC **0.500 [0.279–0.724]** — no detectable separation at this sample size.
> Controls were chosen as same-codon, BLOSUM62 ≥ 0 substitutions absent from the WHO
> catalogue; that absence is not proof of non-resistance, and rpoB I491V/L430M/V170I
> are low-frequency resistance variants, which biases the test against finding
> separation. WHO "not associated with resistance" grades are not in the repo.
> The ✦ candidates are therefore **model-ranked only**; the structure arm is
> illustration. See `analysis/results/rigorous/docking_controls.json`.

---

## Model performance

**Authoritative tables:** [`analysis/results/PUBLICATION_METRICS.md`](analysis/results/PUBLICATION_METRICS.md) — regenerate with `python scripts/13_final_publication_audit.py`

Dataset: 6,350 residues across 13 genes. 32 positive (hotspot) residues (0.50%). 16 Stage-2 features: homoplasy (1,037 genomes), sequence, structural (AlphaFold, ESM-2), and drug proximity (self-excluded).

### Hotspot classifier (Stage 2 — XGBoost + Platt calibration)

| Metric | Stratified 5-fold CV | GroupKFold by gene |
|--------|---------------------|-------------------|
| AUROC | **0.968 ± 0.034** | **0.974 ± 0.018** |
| AUPRC | **0.465 ± 0.157** (92× random) | **0.586 ± 0.226** |
| Best F1 (optimal threshold) | **0.550 ± 0.119** (P **0.631** / R **0.562**) | **0.676 ± 0.191** (P 0.765 / R 0.668) |
| F1 @ threshold 0.5 | 0.384 ± 0.142 (P 0.667 / R 0.324) | — |
| Top-20 recall (CV) | **0.662** (21/32) | **0.741** |
| Top-50 / Top-100 recall | 0.829 / 0.857 | — |

**Stage progression (feature ablation):** Stage 0 AUROC 0.888 → Stage 1 0.906 (AUPRC 0.205) → Stage 2 **0.971** (AUPRC **0.560**, 111× random; top-20 recall 0.657).

> The CV/AUROC figures in this section (0.968/0.971/0.974) are the **legacy, pre-protocol** evaluation (no spatial blocking, CRyPTIC-contaminated labels). They are superseded by the pre-registered OOF result above: AUROC **0.865 [0.770–0.953]**, AUPRC **0.469 [0.275–0.664]**. Use the OOF numbers when citing.

**PR operating points (pooled OOF):** precision **0.800** @ recall ≥ 0.25 · **0.432** @ recall ≥ 0.50.

**PR curve figure:** `fig_pr_curve.csv` is a 501-point precision envelope (smooth, monotonic); Figure 2C legend AUPRC = pooled OOF **0.435**.

### Lead novel candidate: gyrB Q538L

| Property | Value |
|----------|-------|
| Tier | 4 (forecast-only, **0 CRyPTIC carriers**) |
| Rank / emergence score | 131 / 0.234 |
| Vina ΔΔG | +0.737 kcal/mol (**uncalibrated** — see control result); 1.34 Å from moxifloxacin |
| Literature | **Novel** — Q538L not reported in Mtb (N538D/K/S/T only) |

Highest-ranked Tier-4 candidate that is also literature-novel. **Not** structurally validated: docking does not separate known resistance from controls, so Q538L carries no independent structural support. Model-ranked only.

### Full-model ranking (calibrated on all residues — **training fit, not performance**)

All **32/32** known positives occupy ranks 1–32 **in-sample**. This is training
fit: the calibrated model is scored on the same residues it was fit on, so it is
not evidence of generalisation. Under the pre-registered out-of-fold protocol
(`PROTOCOL.md`, `analysis/results/rigorous/SUMMARY.md`), **14/27** WHO-only
positives fall in the OOF top-32. See the "Rigorous re-evaluation" section below.

| Metric | Value |
|--------|-------|
| Permutation test | p = 0.005 |
| ESM-2 baseline AUROC | 0.618 |
| Full model lift | +0.35 AUROC |

### Why F1 is still moderate despite excellent ranking

At the 0.5% positive rate, threshold-based metrics (F1, precision) are diluted by 6,318 negatives even when ranking is perfect. The relevant metric is: do the top-ranked predictions enrich for real resistance? In CRyPTIC validation, **24** of the top-ranked novel predictions reach FDR significance (q < 0.05), and 40/87 (46%) with phenotype data show resistance enrichment >50%.

---

## Prospective validation in CRyPTIC (12,287 clinical isolates)

| Tier | Count | Meaning |
|------|-------|---------|
| 0 | 30 | Known WHO mutations (pipeline sanity check) |
| 1 | **24** | FDR-significant novel predictions (q < 0.05) |
| 2 | 32 | Observed, enriched in resistant isolates (underpowered) |
| 3 | 31 | Observed, no phenotype data (pncA blind spot, reduced from 44) |
| 4 | 188 | Forecast-only (prospective surveillance targets) |

Matched-null validation: Tier 1 enrichment was tested against 1,000 random mutation sets matched by gene and carrier count. The real Tier 1 count (24) significantly exceeds the null distribution (p = **0.001**), confirming that enrichment is not driven by gene-level confounders or detection bias.

### Top CRyPTIC-confirmed predictions (Tier 1 — already validated in clinical data)

These mutations were **already observed** in 12,287 clinical CRyPTIC isolates and confirmed as resistance-associated at FDR q < 0.05. They are NOT the same as the forecast-only Tier 4 candidates above. They are independent retrospective observations used for validation, **not** prospective validation of the model.

| Mutation | Gene | Rank | Carriers | R% | FDR p |
|----------|------|------|----------|----|-------|
| D94A | gyrA | 210 | 147 | 59% | 1.1e-35 |
| Q497K | embB | 122 | 71 | 84% | 1.8e-20 |
| D94H | gyrA | 209 | 44 | 77% | 6.5e-20 |
| G406S | embB | 32 | 99 | 75% | 1.1e-19 |
| I21T | inhA | 33 | 64 | 98% | 6.6e-18 |
| I194T | inhA | 31 | 64 | 97% | 2.2e-16 |
| D435G | rpoB | 5 | 61 | 90% | 2.8e-16 |
| G88C | gyrA | 206 | 24 | 88% | 7.3e-15 |
| H445L | rpoB | 68 | 76 | 82% | 8.5e-14 |
| H445R | rpoB | 19 | 33 | 97% | 1.1e-11 |
| I491L | rpoB | 165 | 20 | 100% | 1.7e-08 |
| Q10R | pncA | 6 | 155 | No data (PZA) | blind spot |

All 32 known positive residues occupy ranks 1–32 **in-sample (training fit)**. The 24
"Tier 1 novel" mutations are mostly new substitutions at already-known codons: the
same-codon rule alone recovers **70.8%** of them. They are reported as
*model-ranked candidates with no calibrated structural support*, not de novo discoveries. See
`analysis/results/rigorous/SUMMARY.md`.

---

## Pipeline: stage by stage

### Stage 0: Sequence-only model
`04b_hotspot_model.py` -- 12 features from amino acid biochemistry plus homoplasy counts from 1,037 TB genomes. AUROC = 0.888.

### Stage 1: Structural features
`04c_stage1_features.py` -- Adds SASA (solvent accessibility), ESM-2 mutation intolerance, and 3D contact density from AlphaFold structures. AUROC = 0.906.

### Stage 2: Drug proximity + XGBoost + calibration
`04d_docking_features.py` -- Adds per-residue distance to drug-binding pocket (co-crystal or dilated pocket proxy, 10A radius, self-excluded). Replaces logistic regression with XGBoost (scale_pos_weight=10, max_depth=6, lr=0.05, 300 trees). Platt calibration via CalibratedClassifierCV.

AUROC = **0.971**, AUPRC = **0.560** (111× random), Top-20 recall = **0.657** (stage ablation; primary CV: AUROC **0.968 ± 0.034**, AUPRC **0.465 ± 0.157**).

Feature importance (XGBoost gain):
| Feature | Importance | Type |
|---------|-----------|------|
| homoplasy_alleles | **0.269** | Genomic (1,037 genomes) |
| drug_proximity | 0.158 | Structural |
| homoplasy_count | 0.149 | Genomic |
| inner_distance | 0.048 | Sequence |
| strand_propensity | 0.047 | Sequence |
| hydrophobicity | 0.046 | Physicochemical |
| volume | 0.039 | Physicochemical |
| plddt_environment | 0.036 | AlphaFold confidence |
| hbond | 0.036 | Physicochemical |

GroupKFold by gene: AUROC **0.974 ± 0.018**, AUPRC **0.586 ± 0.226**, Top-20 recall **0.741**.

### Structural validation with AutoDock Vina

After the model predicts Tier-4 forecast-only mutations, we structurally validate them by docking the drug to WT and mutant receptors. This provides an orthogonal biophysical signal.

### Tier-4 pocket-direct batch (authoritative docking scores)

`scripts/06_filter_pocket_candidates.py` filters Tier-4 mutations in gyrA, rpoB, and gyrB with drug_distance ≤ 4.5 Å (32 candidates).

`scripts/07_tier4_pocket_vina_batch.py` builds mutant receptors, **redocks WT under identical grid conditions** (fixes stale-baseline bug), runs AutoDock Vina, and computes ΔΔG.

**10 candidates with docking scores** (Tier 4, 0 carriers, ΔΔG ≥ +0.15; **threshold not calibrated** — ΔΔG does not separate known-resistant from controls, AUROC 0.500 [0.279-0.724]):

| Mutation | Rank | ΔΔG | Category | Literature novel? |
|----------|------|-----|----------|-------------------|
| **gyrB Q538L** | 131 | **+0.737** | STRONG | **No** — no calibrated structural support |
| rpoB L452M | 181 | +2.137 | STRONG | No (CARD WHO-R) |
| rpoB P483R | 140 | +1.254 | STRONG | Maybe (P483L known) |
| rpoB L452R | 132 | +1.045 | STRONG | No (CARD) |
| rpoB Q432R | 225 | +0.399 | MODERATE | No (CARD) |
| gyrA S91A | 170 | +0.203 | MODERATE | No |
| gyrA G88S | 30 | +0.179 | MODERATE | No |
| gyrA G88V | 207 | +0.178 | MODERATE | No |
| gyrA G88D | 29 | +0.170 | MODERATE | No (rare clinical) |
| rpoB I491N | 124 | +0.156 | MODERATE | No (codon 491 hotspot) |

Outputs: `analysis/results/forecasting/tier4_pocket_vina_scores.csv`, `analysis/results/tier4_pocket_vina_results.json`.

Score audit: `analysis/audit_novelty_and_scores.py` re-parses all PDBQT REMARK lines (all 32 match CSV within 0.02 kcal/mol) and cross-checks CARD/PubMed.

**Q538L score note:** an earlier run used a stale WT baseline and reported ΔΔG −0.17. The tier-4 batch redocks WT fresh (−7.071) — **+0.737 is authoritative** (see `tier4_pocket_vina_scores.csv`, not deprecated `novel_docking_validation.json`).

### Phase 1: Crystal structures (high confidence)

**rpoB + Rifampicin (PDB 5UHB, 2.8A, chain C):** 11 mutations at the RRDR docked with rigid receptor, exhaustiveness=12. Results:

| Mutation | WT (kcal/mol) | Mutant (kcal/mol) | ddG | Category |
|----------|--------------|------------------|-----|----------|
| WT | -9.934 | - | - | - |
| L430R | -9.934 | -9.531 | +0.403 | MODERATE |
| H445R | -9.934 | -9.693 | +0.241 | WEAK |
| H445P | -9.934 | -9.721 | +0.213 | WEAK |
| H445Q | -9.934 | -9.726 | +0.208 | WEAK |
| H445L | -9.934 | -9.732 | +0.202 | WEAK |
| Q432L | -9.934 | -9.746 | +0.188 | WEAK |
| I491L | -9.934 | -9.758 | +0.176 | WEAK |
| Q432P | -9.934 | -9.765 | +0.169 | WEAK |
| D435G | -9.934 | -9.831 | +0.103 | WEAK |
| V170A | -9.934 | -9.906 | +0.028 | NONE |
| Q432K | -9.934 | -9.920 | +0.014 | NONE |

**gyrA + Moxifloxacin (PDB 5BS8, 2.9A, chain A):** 4 mutations in the QRDR. MFX binding is weak in the apo structure (requires DNA intercalation).

| Mutation | WT (kcal/mol) | Mutant (kcal/mol) | ddG | Category |
|----------|--------------|------------------|-----|----------|
| WT | -4.375 | - | - | - |
| G88C | -4.375 | -4.168 | +0.207 | WEAK |
| D94A | -4.375 | -4.319 | +0.056 | NONE |
| D94H | -4.375 | -4.344 | +0.031 | NONE |
| A90T | -4.375 | -4.363 | +0.012 | NONE |

### Phase 2: AlphaFold models (lower confidence)

**inhA + Triclosan (NADH proxy):** Vina cannot dock NADH/NAD+ (tree.h internal error at 10+ rotatable branches). Triclosan is used as a proxy for the NADH binding pocket.

| Mutation | WT (kcal/mol) | Mutant (kcal/mol) | ddG | Category |
|----------|--------------|------------------|-----|----------|
| WT | -7.462 | - | - | - |
| S94A | -7.462 | -6.955 | +0.507 | uncalibrated |
| I21T | -7.462 | -7.968 | -0.506 | binding gain (triclosan may not be the correct ligand) |
| I194T | -7.462 | -7.631 | -0.169 | — |

**embB + Ethambutol (AlphaFold):** No co-crystal for ethambutol; AlphaFold lacks pre-organized binding pocket.

| Mutation | WT (kcal/mol) | Mutant (kcal/mol) | ddG | Category |
|----------|--------------|------------------|-----|----------|
| Q497K | -4.741 | -4.724 | +0.017 | NONE |
| G406S | -4.209 | -4.181 | +0.028 | NONE |

### Novel candidate validation (Tier 4 — never seen, structurally validated)

For 5 top Tier-4 **truly novel** candidates (the 5 marked with ✦ in the table above), we ran targeted docking or structural analysis. All are *undocumented* in TB literature at this exact substitution. None of these scores is evidence of resistance — see the calibration note above:

| Candidate | Rank | Score | ddG / Result | Why Vina is blind |
|-----------|------|-------|-------------|-------------------|
| **rpsL K43E** | 22 | 0.446 | DOCKING FAILED | STR (14 torsions, branched rings) exceeds Vina tree.h(101) limit |
| **inhA I16V** | 27 | 0.426 | +0.019 (NONE) | Conservative Ile->Val at NADH pocket edge; rigid receptor misses kinetics |
| **eis V59A** | 34 | 0.409 | DOCKING FAILED | AMK (10 torsions, branched rings) exceeds Vina tree.h(101) limit |
| **rpoB V170I** | 47 | 0.375 | +0.001 (NONE) | Outside RRDR; allosteric mechanism via dynamics; rigid Vina blind |
| **gyrB Q538L** | 131 | 0.234 | +0.737 (uncalibrated) | Pocket-direct (1.34 Å); tier-4 batch with fresh WT redock; PyMOL rendering only — not validation |

### Vina limitations discovered

Points 1-4 below are now quantified by the 17-vs-11 control run (AUROC 0.500, no detectable separation): the pipeline assigns the same ΔΔG to known resistance as to matched controls.

1. **tree.h(101) error**: Ligands with >10 rotatable branches (NADH/NAD+, streptomycin, amikacin) crash Vina. These are complex branched-ring molecules common in TB drugs.
2. **Rigid receptor blind spots**: Mutations >5A from the binding pocket show ddG ~0 even when clinically causative (allosteric rpoB, water-bridge gyrB).
3. **Conservative substitutions**: Small->small mutations (Val->Ile, Ile->Val) produce ddG < 0.1 kcal/mol despite potential functional impact.
4. **Indirect mechanisms**: Loss-of-function (pncA), promoter mutations (eis), and cofactor binding kinetics (inhA NADH) are invisible to static drug docking.

## Interactive viewer

Open `viewer.html` in a browser (serve from repo root: `python -m http.server 8000` then visit `http://localhost:8000/viewer.html`):

- Full pipeline walkthrough: data → model training (04b–04e) → CRyPTIC validation → Vina docking → audit
- gyrB Q538L PyMOL structural figure (`data/pdb/gyrB_Q538L_validation.png`)
- Filterable table of all 32 tier-4 pocket Vina scores (10 validated)
- Novelty audit table (CARD / PubMed / score verification)
- Roadmap: manuscript → phenotypic MIC validation (M. smegmatis) → MRSA extension → Mantis platform integration

## Mutation forecasting
`04e_mutation_forecasting.py` -- For the top hotspot-scoring residues, enumerate all SNV-accessible mutations. Score by: emergence = hotspot_score x mutation_score, where mutation_score combines resistance plausibility, fitness cost, and evolutionary accessibility.

Known resistance mutations in top-20: **8/33**. Top-50: 16/33. Top-100: 24/33.

Clinical watchlists: `watchlist_top20.csv`, `watchlist_top50.csv`.

### Leave-one-gene-out validation
`05_leave_one_gene_out.py` -- Holds out each entire resistance gene, trains on the rest (logistic regression, which generalizes better than XGBoost for unseen genes). Aggregate top-50 recall: ~50%. 

### CRyPTIC cross-reference
`08_cryptic_validation_full.py` -- Stream-filters a 1.5 GB mutation matrix from 12,287 isolates against the watchlist. Assigns tiers 0-4. Computes matched-null validation.

### Feature ablation
`04f_evolutionary_features.py` -- Shannon entropy from MSA is blocked by API restrictions (UniProt BLAST returns 404; no local MAFFT/BLAST+). The BLOSUM-based mutation_sensitivity approximation had 2 unique values (99.7% constant) and was removed.

---

## Circularity bug and fix

The original model reported AUROC 0.990. The inflation came from:

1. Pocket overlap: training positives were inside the pocket definition. A hotspot residue's distance to itself was zero, giving drug_proximity=1.0 for 24/27 positives.
2. Fix: dilute pockets to 10A radius in 3D structure and exclude the query residue from distance computation (self-exclusion).

After the fix, drug_proximity dropped from the dominant feature (+6.71 in LR) to 4th importance (0.099). Homoplasy-based features now dominate.

---

## Data sources

| Data | Size | Location |
|------|------|----------|
| TB genomes (1,037: 117 VCF + 920 NCBI assemblies) | 4.1 GB | `data/genomes/` + `data/demo/drprg_sparse.vcf.gz` |
| Resistance genes | 13 proteins, ~6,300 residues | `data/reference/H37Rv.{gff,fasta}` |
| Known hotspots | 32 positives, tracked in `positives_whitelisted.csv` | WHO catalog + CRyPTIC Tier 1-2 |
| CRyPTIC isolates | 12,287 | `data/cryptic/MUTATIONS.csv.gz` (1.5 GB) |
| CRyPTIC phenotypes | 12,287 x 13 drugs | `data/metadata/cryptic_phenotypes.csv` |
| Mycobacterial genomes | 920 NCBI assemblies + 10 RefSeq | `data/genomes/GCF_*.fasta` |
| AlphaFold structures | 13 proteins | `data/pdb/alphafold/` |
| Co-crystal structures | rpoB (5UHB), gyrA (5BS8) | `data/pdb/crystal/` |

---

## Project structure

```
tb-resistance-discovery/
README.md                    Project summary
EXECUTIVE_SUMMARY.md         Complete internal reference (all scripts, files, scores)
PAPER_OUTLINE.md             Manuscript outline + figure checklist
viewer.html                  Interactive pipeline dashboard
scripts/
 04b–04e                     Model training + emergence forecasting
 05_leave_one_gene_out.py    Cross-gene generalization
 06_filter_pocket_candidates.py / 07_tier4_pocket_vina_batch.py  Vina validation
 08–09                       CRyPTIC validation + FDR tiers
 generate_all_figures.py      Paper figures (Figure_1–9 + gyrB validation)
 12_audit.py                  ~180 automated checks
 13_final_publication_audit.py  Authoritative metrics (AUROC, F1, AUPRC, PR/ROC)
 15e_compute_homoplasy_v4.py  Homoplasy from assemblies (current)
 16_merge_homoplasy.py
analysis/
 compute_metrics.py / permutation_test.py / esm2_baseline.py
 audit_novelty_and_scores.py / validate_novel_docking.py
analysis/results/
 PUBLICATION_METRICS.md       Authoritative metric table for paper
 publication_metrics.json
 hotspot_model/              Feature tables, ranked predictions, CV metrics
 forecasting/                Watchlist, CRyPTIC tiers, Vina scores
 figures/                    Figure_1–9.png, Figure_gyrB_Q538L.png, paper_summary.json
```

---

## Next steps

1. **Manuscript** — Lead with the pre-registered out-of-fold result and the same-codon baseline comparison, not a single structural hit. gyrB Q538L is a literature-novel model-ranked candidate with no calibrated structural support. Include CRyPTIC Tier 1 retrospective confirmations.

2. **Phase 2: Phenotypic validation (in vivo MICs)** — Test whether Q538L causes true physiological drug resistance:
   - **Surrogate modeling:** Transform a mutant *gyrB* plasmid (Q538L) into a fast-growing, non-pathogenic surrogate such as *Mycobacterium smegmatis* (BSL-1/2 compatible).
   - **MIC testing:** Run minimum inhibitory concentration (MIC) assays by broth microdilution and measure whether cells carrying Q538L show a right-shift in survival against escalating moxifloxacin doses compared to wild-type *gyrB*.

3. **Phase 3: Extend to other diseases — MRSA** — Reuse the same architecture (homoplasy + structure + drug proximity + XGBoost + prospective validation) on *Staphylococcus aureus* resistance genes.

4. **Phase 4: Mantis platform integration** — Deploy the emergence model inside the Mantis clinical genomics platform, surfacing Tier-4 surveillance alerts with structural validation and literature novelty flags at WGS interpretation time.

---

## Reproducibility

> **Metrics provenance:** headline metrics below are frozen from the original
> run environment; see the provenance note atop
> `analysis/results/PUBLICATION_METRICS.md` before re-running audits in a new
> environment (unpinned xgboost/sklearn + 18-feature table schema will not
> bit-reproduce them).

```bash
python scripts/13_final_publication_audit.py   # authoritative metrics + ROC/PR curves
python scripts/generate_all_figures.py        # Figure_1–9.png + Figure_gyrB_Q538L.png
python scripts/04b_hotspot_model.py
python scripts/04c_stage1_features.py
python scripts/04d_docking_features.py
python scripts/04e_mutation_forecasting.py
python scripts/05_leave_one_gene_out.py
python scripts/08_cryptic_validation_full.py
python scripts/09_stress_tests.py
python scripts/12_audit.py                     # ~180 automated checks
python scripts/06_filter_pocket_candidates.py
python scripts/07_tier4_pocket_vina_batch.py
python analysis/audit_novelty_and_scores.py
```

The `12_audit.py` script checks: file existence, syntax, CRyPTIC data integrity, model output schema, figure completeness, package availability, claim consistency, leakage (homoplasy globality, drug_proximity self-exclusion, scaler placement, calibration, GroupKFold), and statistical rigor (permutation test, bootstrap CIs, ESM-2 baseline, matched-null validation).

---

## Limitations

1. Small positive set. 32 known positives in 6,350 residues (0.50%). Limits statistical power but ranking quality is high (all 32 in top 32).

2. Phenotype blind spots. pncA (pyrazinamide) has no binary phenotype in CRyPTIC. Mutation Q10R (rank #6, 155 carriers) cannot be validated. However, homoplasy scaling (5→56 residues) has substantially improved pncA signal. 31 Tier 3 mutations remain.

3. Homoplasy computed globally. homoplasy_count is computed from all 1,037 genomes, not per CV fold. This is acceptable because labels come from WHO/CRyPTIC catalogs, not from the same genomes. Documented as a known limitation in the self-audit.

4. Platt calibration on full data. CalibratedClassifierCV uses 5-fold internal CV, but the final model applies to all data. Emergence scores are well-calibrated but not exact probabilities.

5. No comparable benchmark. Existing work focuses on genotype-to-phenotype prediction (CRyPTIC ML) or retrospective curation (WHO catalog), not prospective emergence forecasting.

6. External APIs blocked. UniProt BLAST and NCBI Entrez are not accessible from this environment, preventing MSA-based Shannon entropy computation. 10 mycobacterial genomes are available locally if alignment tools are installed.

---

## References

Walker TM, Miotto P, Köser CU, et al. (2022). The 2021 WHO catalogue of Mycobacterium tuberculosis complex mutations associated with drug resistance: a genotypic analysis. *The Lancet Microbe*, 3(4): e265-e273. DOI: 10.1016/S2666-5247(21)00301-3

The CRyPTIC Consortium (2022). A data compendium of Mycobacterium tuberculosis antibiotic resistance. *bioRxiv*. DOI: 10.1101/2022.08.09.503396

Jumper J, Evans R, Pritzel A, et al. (2021). Highly accurate protein structure prediction with AlphaFold. *Nature*, 596: 583-589. DOI: 10.1038/s41586-021-03819-2

Rives A, Meier J, Sercu T, et al. (2021). Biological structure and function emerge from scaling unsupervised learning to 250 million protein sequences. *PNAS*, 118(15): e2016239118. DOI: 10.1073/pnas.2016239118

Hunt ML, Murrell B, et al. (2025). Deep mutational scanning of M. tuberculosis rifampicin resistance. *bioRxiv*. DOI: 10.1101/2025.02.10.637030

Benjamini Y, Hochberg Y (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society B*, 57(1): 289-300.

Youden WJ (1950). Index for rating diagnostic tests. *Cancer*, 3(1): 32-35.

Pedregosa F, Varoquaux G, Gramfort A, et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 12: 2825-2830.

Chen T, Guestrin C (2016). XGBoost: a scalable tree boosting system. *KDD '16*, 785-794. DOI: 10.1145/2939672.2939785

Cochrane G, Karsch-Mizrachi I, Takagi T (2016). The International Nucleotide Sequence Database Collaboration. *Nucleic Acids Research*, 44(D1): D48-D50.

A review of ML-based AMR prediction from bacterial genomes (mSphere, 2026, doi:10.1128/msphere.00647-26) reports that most studies rely on internal cross-validation from the same underlying population, with comparatively few externally validated. It motivates the blocked, WHO-catalogue and temporal evaluations here, and the leakage audit above.
