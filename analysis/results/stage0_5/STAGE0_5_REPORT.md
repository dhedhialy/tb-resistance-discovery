# Stage 0.5: Structural Extractor Pre-Gate

**Status: FAILED.** The pre-registered structural score does not beat the
ESM-2 baseline on the frozen six-assay ProteinGym panel. Per the protocol, the
structural arm is dropped from B8 and no structural feature enters the TB
model.

- Protocol: `STAGE0_5_PROTOCOL.md`, SHA-256 `9e20ec4c78711488ef93199fe53ce6dc8e51d4f79d4729723b10c9fabe53cb8a`
- Manifest frozen before scoring: `analysis/results/stage0_5/run_manifest.json`
- All inputs hash-verified; no input changed after the freeze.
- Scores: ESM-2 650M masked marginal vs ProteinMPNN `v_48_020`, 16 fixed
  autoregressive orders averaged, zero-shot, no fine-tuning.
- Bootstrap: 1,000 paired resamples over mutations per assay; 1,000 resamples
  over assays for the mean.

## 1. Result

| Assay | n | ρ ESM-2 | ρ ProteinMPNN | Δρ [95% CI] | Kendall τ ESM-2 / MPNN | Top-10% recall ESM-2 / MPNN |
|---|---:|---:|---:|---:|---:|---:|
| ESTA_BACSU_Nutschel_2020 | 2172 | 0.300 | 0.529 | +0.230 [+0.193, +0.269] | 0.202 / 0.371 | 0.175 / 0.272 |
| NUSG_MYCTU_Tsuboyama_2023_2MI6 | 1019 | 0.561 | 0.751 | +0.190 [+0.149, +0.232] | 0.400 / 0.539 | 0.510 / 0.343 |
| BLAT_ECOLX_Stiffler_2015 | 4996 | 0.731 | 0.590 | -0.141 [-0.162, -0.120] | 0.536 / 0.408 | 0.432 / 0.270 |
| AMIE_PSEAE_Wrenbeck_2017 | 6227 | 0.557 | 0.380 | -0.177 [-0.199, -0.152] | 0.387 / 0.259 | 0.368 / 0.178 |
| PTEN_HUMAN_Matreyek_2021 | 5083 | 0.465 | 0.467 | +0.002 [-0.021, +0.022] | 0.321 / 0.318 | 0.272 / 0.248 |
| CCR5_HUMAN_Gill_2023 | 6137 | 0.347 | 0.313 | -0.035 [-0.057, -0.014] | 0.237 / 0.211 | 0.295 / 0.195 |

**Across assays:** mean Δρ = **+0.0115**, 95% CI
**[-0.0996, +0.1345]**;
Δρ > 0 in **3/6** assays; significantly harmed in
**3** assays
(BLAT_ECOLX_Stiffler_2015, AMIE_PSEAE_Wrenbeck_2017, CCR5_HUMAN_Gill_2023).

## 2. Gate

| Criterion | Result | Pass |
|---|---|---|
| Mean Δρ > 0 and 95% CI excludes zero | +0.0115 [-0.0996, +0.1345] | **No** |
| Δρ > 0 in at least 4 of 6 assays | 3/6 | **No** |
| No assay significantly harmed | 3 harmed | **No** |

The gate fails on all three criteria. There is no rescue: no assay was dropped,
no score was changed, and no metric was changed after seeing results. SKEMPI was
secondary and cannot rescue a failed primary gate.

## 3. What the pattern means

The structural score is not uniformly worse. It is **better on the two
stability assays**:

- `ESTA_BACSU` thermostability: Δρ +0.230
- `NUSG_MYCTU` proteolysis stability: Δρ +0.190

It is **neutral on PTEN expression/stability**
(Δρ +0.002), and **worse on the
function, activity and binding assays**:

- `BLAT_ECOLX` ampicillin fitness: Δρ -0.141
- `AMIE_PSEAE` growth/activity: Δρ -0.177
- `CCR5_HUMAN` binding: Δρ -0.035

That is the expected failure mode of an inverse-folding model: ProteinMPNN is
trained to recover sequences compatible with a backbone, so it captures
structural stability better than enzymatic activity, organismal fitness or
binding. ESM-2's evolutionary statistics carry functional constraints that the
structure-only score does not.

The per-order Spearman ρ is stable across the 16 decoding orders (SD
0.006–0.014),
so the failure is not decoding-order noise. The two scores are only moderately
correlated (Spearman ≈ 0.52–0.59 per assay), so the structural score is not
merely redundant; it is simply not better on this panel.

One secondary metric diverges: on NUSG, ProteinMPNN has higher Spearman ρ but
lower top-10% recall (0.343
vs 0.510), i.e. it
ranks the bulk better but compresses the extreme deleterious tail. This does not
change the gate, which is defined on Spearman ρ.

## 4. Consequence for TB

- **B8 is not fit.** The RIF result remains the pre-registered B1–B7 comparison,
  with the strongest baseline selected on training CV, not on test AUROC.
- **No structural feature enters any TB arm** on the basis of this result.
- This is a negative result about *this* structural score, not proof that
  structure is irrelevant to TB resistance. A different pre-specified structural
  score (e.g. FoldX-style ddG, pocket geometry, ligand docking) would require
  its own frozen gate before entering B8.
- Stage 0.5 does not test TB drug-resistance prediction. It tests whether the
  structural score carries information beyond ESM-2 on external mutation-effect
  data. On this panel, it does not, on average, under the frozen criterion.
- Report the negative Stage 0.5 result alongside the TB results. Do not bury it.

## 5. Caveats

- ProteinMPNN is an inverse-folding model, not a biophysical ΔΔG predictor; the
  stability/function split is consistent with its training objective.
- The six assays were fixed before scoring. No assay was added, dropped or
  reweighted after seeing results.
- ESM-2 650M is a strong zero-shot baseline. The comparison is zero-shot vs
  zero-shot; neither model was fine-tuned on ProteinGym.
- The gate uses Spearman ρ over all eligible single mutants; it does not weight
  variants by clinical frequency or relevance.
- The ProteinMPNN score is an average over K=16 fixed decoding orders. The
  amendment that introduced K=16 was logged before any score was computed; the
  per-order SD shows the average is stable.
- SKEMPI was not used. It was a secondary robustness check and cannot rescue a
  failed primary gate.

## 6. Files

- `analysis/results/stage0_5/stage0_5_results.json` — all metrics and gate.
- `analysis/results/stage0_5/stage0_5_per_assay.csv` — per-assay table.
- `analysis/results/stage0_5/stage0_5_scores.csv` — mutation-level scores.
- `analysis/results/stage0_5/scores/` — per-assay score tables and cache metadata.
- `analysis/results/stage0_5/figures/` — per-assay scatter plots and Δρ forest plot.
- `analysis/results/stage0_5/run_manifest.json` — input/output hashes and gate.

## 7. Reproduction

```bash
python3 scripts/60_stage0_5_manifest.py   # only before scoring; guarded after
python3 scripts/61_stage0_5_score.py
python3 scripts/62_stage0_5_report.py
```
