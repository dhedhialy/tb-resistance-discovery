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
- 323 of those 513 carry a **non-synonymous fabG1 promoter** variant
  (285 of them `c-15t`) that the frozen INH models never saw;
- 190 isolates (4.3%) remain unexplained after that.

> **Correction (post-review).** Earlier versions of this document and its
> summary reported "165 explained / 348 remaining" and then "348 explained /
> 165 remaining", and before that "7.1% -> 2.0%". All are withdrawn. The
> script's output key `unexplained_with_fabG1` counted isolates that *have*
> fabG1, and the first count included synonymous coding fabG1 variants
> (e.g. L203L, G241G) and any fabG1 row rather than promoter-only. The
> corrected run (`analysis/results/fabg1_check.json`) reports 323 explained,
> 190 remaining. The numbers are corrected here in a separate commit so the
> pre-rerun record stays visible.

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

**How each baseline handles the new feature (pre-specified).**

- **B3 (catalogue carrier):** the WHO-2021 INH R rows for fabG1 in the frozen
  catalogue are used as-is. If the catalogue has no fabG1 INH R row, B3 is
  unchanged; fabG1 promoter variants enter only through B4/B6.
- **B4 (recurrence):** promoter variants use their nucleotide `POSITION`
  (negative upstream), so recurrence is computed at those promoter positions
  exactly as for existing promoter rows.
- **B5 (ESM-2):** promoter variants have no protein residue and contribute
  0.0, consistent with `INH_MXF_AMENDMENT.md`.
- **B6 (position one-hot):** promoter positions are added as ordinary
  position columns, training-present only.

**What counts as "changes a conclusion" (fixed before the rerun).** A
conclusion changes only if the B7 fold-mean moves outside the paired
subject-cluster bootstrap 95% interval of the before-minus-after difference,
or if the sign of a powered-fold B7-minus-B3 comparison flips. Anything
smaller is reported as "no material change".

## 3. Expected reporting

A table of INH B7 per fold before and after, the change in unexplained
fraction, and an explicit statement of whether the fabG1 mapping changes any
conclusion. If it does not, that is reported as such; if it does, the earlier
INH numbers are marked superseded.

## 4. Not claimed

- No change to RIF or MXF.
- No new drug, cohort or fold.
- No tuning against the rerun result.
