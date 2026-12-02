# Amendment: phylogeny-based homoplasy for B4

**Parent protocol:** `PRE_REGISTRATION.md`, SHA-256
`fa1badd8990e0eccb9014c824f3f53cc1b79919409333da7c90fb578d5705e52`
**Frozen splits:** `splits/tb_v1/` at commit
`5edec1f8e1960d3ba45ad92aed442cadf72dfe72`
**Extends:** `INH_MXF_AMENDMENT.md` (B4 definition only)
**Status:** written before any phylogeny-based B4 result was computed.

---

## 1. Problem with the current B4

B4 currently counts **distinct training sublineages** per mutated position
(`training_position_recurrence` in `scripts/50_rif_baselines.py`). This is a
weak homoplasy proxy:

- `SUBLINEAGE_NAME` is UNASSIGNED for roughly 61% of the cohort, and is
  populated almost entirely within L4, so for L1–L3 held-out folds the estimate
  comes from L4 training genomes only.
- It counts *sublineage labels*, not *independent origins*. Two isolates with
  the same mutation in one sublineage count once even if they arose separately,
  and a mutation arising twice inside one sublineage counts once.
- When a training fold has fewer than two assigned sublineages, B4 is undefined
  (see `INH_MXF_AMENDMENT.md` §4), which loses a fold entirely.

## 2. Proposed replacement

For each held-out fold, build a phylogeny from the **training genomes only**,
then score each variant by how many times it is expected to have arisen
independently on that tree:

- **Tree:** inferred once per fold from training-fold genomes, so no test
  genome or test lineage can influence it.
- **Homoplasy score:** for a variant carried by a set of training leaves,
  parse the gains and losses on the tree (Fitch/Sankoff), and count the
  minimum number of origin events. A variant at one tip cluster scores 1; a
  variant that recurs in distantly related clades scores higher.
- **Feature:** B4 stays max-over-carried-positions, but each position's value
  is its origin count instead of its sublineage count. The undefined-B4 case
  disappears as long as the tree has more than one tip.

## 3. Constraints this must respect

- Training-fold only. The tree, the origin counts, and any normalization are
  computed without held-out data.
- No gene-level "any mutation" feature: the count is per position, and
  lineage-marking variants stay excluded (see `INH_MXF_AMENDMENT.md` §3).
- Same folds, cohort, power rule, and metrics as the TB baselines, so the
  result is directly comparable to the frozen B4 numbers.
- Pre-specified before scoring: tree method, model, and any pruning of
  near-identical genomes are fixed here, not chosen after seeing AUROC.

## 4. Inputs available now

| Asset | Location | Status |
|---|---|---|
| Variant calls | `variants/merged.vcf.gz` (plus per-sample VCFs) | present |
| Frozen mutation table | `splits/tb_v1/s3_s4_cohort_mutations.parquet` | present |
| Frozen cohort and folds | `splits/tb_v1/s1_lineage_cohort.parquet` | present |
| Assembly-based homoplasy table | `analysis/results/homoplasy/homoplasy_from_assemblies.csv` | present, **not fold-isolated**, must not be used directly |
| Reference | `reference/H37Rv.fasta` | present |
| Tree | none in repo | **must be inferred per fold** |

## 5. Open choices to fix before running

1. Tree inference method and input (SNP alignment from the VCF, or a
   distance-based tree for speed on ~9k genomes per fold).
2. Whether to collapse near-identical tips first (some genomes differ by a
   handful of SNPs), which changes origin counts.
3. The exact statistic: raw origin count, or origin count normalized by the
   number of tips in the clade carrying the variant.

Once these are fixed and written here, the implementation goes in a new
script that reuses the fold assignment from `scripts/52_inh_mxf_baselines.py`
and emits the same metric artifacts for direct comparison.

## 6. Not claimed

- No test-lineage information enters the tree or the counts.
- No claim that this will beat the frozen B4. It replaces a proxy with a
  better-defined estimator; the AUROC comparison is the evidence.

## 7. Pre-registered sensitivity variants

These are specified in advance and are **not** the primary statistic. They may
only be reported alongside the primary raw origin count, never substituted for
it after seeing a result.

1. **Clade-size-normalized origins.** Raw origin counts favor variants carried
   by large clonal expansions: a variant fixed in a 600-tip clade scores 1 but
   dominates max-over-positions. The normalized variant divides each site's
   origin count by the size of the smallest carrier clade (or, equivalently,
   scores per-origin carrier fraction). It is meant to test whether B4 is
   tracking resistance or lineage size.
2. **Tip-collapsed (deduplicated-haplotype) origins.** Collapse tips that are
   identical across the SNP matrix to one representative before counting.
   This tests whether near-identical isolates inflate raw counts.
3. **Root-state sensitivity.** The primary rule fixes the root to 0 when
   ambiguous. A variant that lets the root take the parsimony-optimal state
   and counts the root transition as an origin is reported as a check on the
   tie-break.

## 8. Subset mechanics check (n = 74, RIF L1 training)

A 74-isolate subset of the RIF L1 training fold was called locally
(bwa/bcftools, haploid) and run end-to-end: 8,154 biallelic SNP sites, NJ tree,
Fitch origins. Results:

- Mean origins per site 1.31; 89.5% of sites single-origin; responsible-site
  hotspots up to 18 origins.
- Univariate RIF discrimination on the subset (29 R / 30 S, HIGH quality):
  B4-old 0.483, B4-new 0.539. Both are near chance and **neither is evidence
  for or against the hypothesis**: the subset is small (SE ~ 0.09), B4-old is
  degenerate because most sublineages are UNASSIGNED, and raw max-origins is
  dominated by ubiquitous lineage variants.

This validates the pipeline mechanics (deterministic, training-isolated,
~4 s at 74 tips), not the B4 hypothesis. Full-cohort origin counts require
cluster-scale read reprocessing and are not claimed here.
