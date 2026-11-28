# Amendment: INH and MXF B1–B7 extension

**Parent protocol:** `PRE_REGISTRATION.md`, SHA-256
`fa1badd8990e0eccb9014c824f3f53cc1b79919409333da7c90fb578d5705e52`
**Frozen splits:** `splits/tb_v1/` at commit
`5edec1f8e1960d3ba45ad92aed442cadf72dfe72`
**Harness:** `scripts/52_inh_mxf_baselines.py`, SHA-256
`b5af8e5dc954a3035d5926558055602071c858728815c47a926c27e94fb71d71`
**Status:** written while the full 1,000-bootstrap / 200-permutation run was in
progress, after a small smoke test but before any full-run result was read.

---

## 1. Scope

The parent protocol instantiates B1–B7 for RIF/`rpoB`. This amendment extends
the same seven baselines, unchanged in meaning, to two multi-gene panels in
Arm A under the existing S1 lineage folds:

| Drug | Genes | Cohort (HIGH, S1) | R / S |
|---|---|---:|---:|
| INH | `katG`, `inhA` | 9,448 | 4,437 / 5,011 |
| MXF | `gyrA`, `gyrB` | 6,740 | 991 / 5,749 |

No new drug, cohort, or fold definition is introduced. S1 is unchanged, and
no subject straddles an S1 fold.

## 2. Fixed feature rules

- **B1** training prevalence; **B2** lineage one-hot (L1–L4).
- **B3** carrier of a WHO-2021 R catalogue variant for that drug, restricted to
  catalogue variants observed in the training folds.
- **B4** maximum training-fold sublineage recurrence over carried positions.
- **B5** maximum ESM-2 650M per-residue intolerance over carried positions.
- **B6** gene × position one-hot, restricted to positions observed in training.
- **B7** fixed union B3 + B4 + B5 + B6 + lineage.

**Position key.** A coding variant uses its amino-acid residue position. A
promoter/intergenic `model_eligible` variant uses its nucleotide `POSITION`
(negative upstream of the CDS). The gene is part of every key, so `katG:315`
and `inhA:315` cannot collide. Promoter positions can enter B4/B6; they cannot
enter B3 (the frozen WHO-2021 table has no INH/MXF promoter R entries) and
contribute 0.0 to B5 (no residue to score).

**No gene-level "any mutation" feature.** B6 is position-level; B4/B5 are
max-over-carried-positions aggregations, not gene-level indicators.

## 3. Lineage-marker exclusion

`PRE_REGISTRATION.md` already names four near-universal lineage-marking
variants. They are excluded from the position-based inputs B4, B5, and B6:

| Gene | Variant | Isolates carrying it |
|---|---|---:|
| `gyrA` | E21Q | 12,273 |
| `gyrA` | G668D | 11,486 |
| `gyrA` | S95T | 11,456 |
| `katG` | R463L | 6,109 |

**Why.** A max-over-positions aggregation that includes these markers collapses
to a gene-level "any mutation" proxy, which the parent protocol bans. The smoke
test showed exactly that: INH B5 was constant (AUROC 0.500) and MXF B4/B5 were
constant, because the max was driven by `katG` R463L or `gyrA` S95T/E21Q rather
than by the drug-specific variant.

**Disclosure.** This exclusion was introduced **after** the smoke test, not in
the original parent protocol. It was fixed before the full run, and the full-run
harness hash above covers it. It is a post-hoc design choice, reported as such.
The markers remain in the raw mutation table and are not used as features. B3 is
unaffected because the frozen WHO-2021 table already calls these variants S.

## 4. Undefined-B4 rule

B4 requires at least two distinct training sublineages and at least two distinct
recurrence values among mutated positions. If either condition fails, B4 is
**undefined**, not a constant model:

- B4 is written as missing (NaN) and excluded from the B4 metrics and deltas.
- B7 receives a zero column for B4 and is therefore effectively B3+B5+B6+lineage.
- The fold is flagged in the manifest and report.

This matters for the L4 held-out fold: its training folds L1–L3 contain only
`UNASSIGNED` sublineages, so B4 cannot be computed without becoming an
any-variant proxy. The guard was added after the first full-run attempt exposed
this, and before the reported full run.

## 5. Power rule

The parent protocol's rule (≥50 R and ≥50 S per held-out fold) is applied
without change:

- **INH:** L1–L4 all powered.
- **MXF:** L2 and L4 powered; **L1 (18 R) and L3 (44 R) are report-only** and
  are excluded from powered-fold summaries and from superiority claims.

## 6. No structural arm

Stage 0.5 failed its frozen gate
(`analysis/results/stage0_5/STAGE0_5_REPORT.md`). B8 is not fitted for INH or
MXF, and no structural, pocket, or stability feature enters B1–B7.

## 7. Not claimed

- No temporal validation. S1 is lineage-held-out, not temporal.
- No mutation-specific ESM-2 effect. B5 is per-residue intolerance.
- No final homoplasy feature. B4 is a coarse training-fold sublineage proxy.
- No interval-censored MIC likelihood. The Spearman ρ uses log2 midpoints and is
  provisional.
- No claim from report-only MXF folds.
