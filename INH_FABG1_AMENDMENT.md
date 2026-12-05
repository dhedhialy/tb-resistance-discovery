# Amendment: fabG1 promoter variants in the INH arm

**Parent protocol:** `PRE_REGISTRATION.md`, SHA-256
`fa1badd8990e0eccb9014c824f3f53cc1b79919409333da7c90fb578d5705e52`
**Frozen splits:** `splits/tb_v1/` at commit `5edec1f8`
**Affects:** INH (`katG`, `inhA`) only. RIF and MXF are unaffected.
**Status:** written before the amended INH rerun.

## 1. Problem

The frozen mutation table (`s3_s4_cohort_mutations.parquet`) contains `katG`
and `inhA` rows but no `fabG1` rows. In CRyPTIC, the `inhA` promoter is
annotated as `fabG1`. Consequently:

- 513 of 4,437 HIGH-quality INH-resistant isolates (11.6%) carry no
  marker-excluded `katG`/`inhA` variant;
- 165 of those 513 carry a `fabG1` promoter variant that the frozen INH
  models never saw;
- after counting `fabG1`, 348 isolates (7.8%) remain unexplained.

The earlier "7.1% -> 2.0%" figure was computed without the pre-registered
lineage-marker exclusion (`katG` R463L) and is withdrawn. The
marker-excluded numbers are 11.6% -> 7.8%.

The INH baseline numbers (B1-B7, including B7 fold mean 0.930) were therefore
estimated on an incomplete variant set. They should not be cited as final
until the rerun below.

## 2. Fix (pre-specified)

1. Stream the raw CRyPTIC `MUTATIONS.csv.gz` for `fabG1` rows in the frozen
   cohort.
2. Map each `fabG1` promoter/intergenic variant into the INH panel as an
   `inhA` promoter feature keyed by its nucleotide `POSITION` (negative
   upstream), matching the existing promoter rule in `INH_MXF_AMENDMENT.md`.
   Coding `fabG1` substitutions are kept as `fabG1` residue positions under a
   distinct gene key so they cannot collide with `inhA` residues.
3. Apply the same lineage-marker exclusion.
4. Rerun B1-B7 on the unchanged S1 folds with the unchanged model, metrics,
   power rule and bootstrap settings.
5. Report INH before vs after (B3, B4, B6, B7 per fold and fold mean). No
   threshold, feature or fold may be changed after seeing the result.

## 3. Expected reporting

A table of INH B7 per fold before and after, the change in unexplained
fraction, and an explicit statement of whether the fabG1 mapping changes any
conclusion. If it does not, that is reported as such; if it does, the earlier
INH numbers are marked superseded.

## 4. Not claimed

- No change to RIF or MXF.
- No new drug, cohort or fold.
- No tuning against the rerun result.
