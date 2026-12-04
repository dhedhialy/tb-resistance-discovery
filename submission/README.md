# TB resistance paper -- code bundle

Leak-controlled resistance baselines for *Mycobacterium tuberculosis*:
lineage-held-out evaluation, variant-specific ESM-2, and interval-censored
MIC statistics.

This bundle accompanies `PAPER_DRAFT.md` and the frozen results in
`analysis/results/FROZEN_RESULTS.md`. It contains the author's analysis code
and the small derived result tables; it does **not** contain raw sequencing
data, reference genomes, or pretrained model weights (see
[External assets](#external-assets-and-attribution)).

## Contents

| Path | What it is |
|---|---|
| `PAPER_DRAFT.md` | Full paper draft (all numbers trace to the frozen results) |
| `analysis/results/FROZEN_RESULTS.md` | Frozen summary: baselines, B5v, censored MIC, transfer checks, negatives, hashes |
| `PRE_REGISTRATION.md` | Frozen protocol, written before any Arm A model |
| `INH_MXF_AMENDMENT.md`, `PHYLO_HOMOPLASY_AMENDMENT.md` | Disclosed amendments (written before their full runs) |
| `splits/tb_v1/` | Frozen cohort, folds and split manifests |
| `scripts/` | Analysis code (index: `submission/SCRIPT_INDEX.md`) |
| `analysis/results/` | Derived tables and reports (hashes in `FROZEN_RESULTS.md`) |
| `data/who/` | WHO mutation catalogue snapshot used for B3 |
| `reference/H37Rv.fna` | H37Rv reference sequence |

## Entry points

Reproduce the frozen TB tables from the repository root:

```bash
# 0. cohort + folds (already frozen in splits/tb_v1/)
python3 splits/tb_v1/generate_splits.py

# 1. baseline ladder B1-B7
python3 scripts/50_rif_baselines.py
python3 scripts/51_rif_baseline_report.py
python3 scripts/52_inh_mxf_baselines.py --drug both
python3 scripts/53_inh_mxf_report.py --drug both

# 2. structural pre-gate (negative result, kept for the record)
python3 scripts/60_stage0_5_manifest.py
python3 scripts/61_stage0_5_score.py
python3 scripts/62_stage0_5_report.py

# 3. local phylogeny mechanics check (needs ENA reads; optional)
python3 scripts/91_call_snps_subset.py
python3 scripts/92_snp_distance_nj_origins.py

# 4. variant-specific ESM-2 (B5v)
python3 scripts/93_variant_esm2.py
python3 scripts/93_variant_esm2.py --genes katG inhA gyrA gyrB \
    --out analysis/results/esm2_variant/other_genes
python3 scripts/94_b5v_eval.py
python3 scripts/95_union_swap.py
python3 scripts/96_b5v_eval_multi.py

# 5. interval-censored MIC + matched null
python3 scripts/97_censored_mic_matched_null.py

# 6. transfer checks
python3 scripts/98_transfer_checks.py

# 7. regenerate the frozen summary
python3 scripts/99_freeze_summary.py
```

Steps 1-2 and 4-7 run on a laptop CPU. Step 3 downloads sequencing reads and
takes hours; it is optional and only reproduces the mechanics check.

## Frozen commits and artifacts

| Commit | Contents |
|---|---|
| `5edec1f8` | Frozen splits (`splits/tb_v1/`) |
| `92d213f` | RIF B1-B7 harness and results |
| `f5d3281` | INH/MXF B1-B7 harness and results |
| `ddb0edf` | Variant-specific ESM-2 (B5v) |
| `8e83af7` | Interval-censored MIC + matched null |
| `dd9d745` | Transfer checks + `FROZEN_RESULTS.md` |
| `57de663` | `PAPER_DRAFT.md` |

The authoritative SHA-256 list for every derived table is the
"Source hashes" section of `analysis/results/FROZEN_RESULTS.md`; regenerate it
with `python3 scripts/99_freeze_summary.py`. Manifests next to each result
directory record inputs, parameters and hashes for that run.

## External assets and attribution

These are **not** included in the bundle; they retain their upstream terms.

| Asset | Source | Used for |
|---|---|---|
| CRyPTIC phenotypes, variants, metadata | CRyPTIC consortium (EBI/ENA, Zenodo) | Cohort and labels |
| WHO catalogue of resistance mutations | WHO | B3 catalogue carrier |
| H37Rv reference genome | NCBI | Coordinates, ESM-2 context |
| ESM-2 650M weights | Meta AI, via HuggingFace | B5, B5v |
| ProteinGym assays | ProteinGym (Notin et al.) | Stage 0.5 pre-gate |
| ProteinMPNN | Dauparas et al. | Stage 0.5 structural score |

Third-party software: XGBoost, scikit-learn, pandas, numpy, scipy,
Biopython, RDKit, transformers/PyTorch, matplotlib. All analysis code in
`scripts/` and `splits/` is the author's own.

## Not included

- Raw reads, alignments and VCFs (`data/cryptic/`, `data/phylogeny_local/`)
- Model weights and cached embeddings
- Scratch files, logs from superseded runs, and anything after the freeze

## Figure conventions

Following the reference paper's format: multi-panel figures (A, B, C) with
legends collected at the end of the manuscript, and detailed tables in
Supporting Information.
