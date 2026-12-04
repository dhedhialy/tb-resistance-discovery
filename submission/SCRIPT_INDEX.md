# Script index

One row per script that contributes to the TB paper. "Reproduces" names the
frozen artifact the script writes; hashes are in
`analysis/results/FROZEN_RESULTS.md`.

| Script | Purpose | Key inputs | Outputs | Reproduces |
|---|---|---|---|---|
| `splits/tb_v1/generate_splits.py` | Cohort, S1 lineage folds, subject grouping, S2-S4 split tables | CRyPTIC metadata + mutations, WHO catalogue | `splits/tb_v1/*.parquet`, manifests | Frozen splits (`5edec1f8`) |
| `scripts/50_rif_baselines.py` | RIF B1-B7 harness: XGBoost, subject-cluster bootstrap, permutation null | `splits/tb_v1/`, WHO, ESM-2 hotspot table | `analysis/results/tb_v1/rif_baselines/*` | RIF baseline tables |
| `scripts/51_rif_baseline_report.py` | Render the RIF baseline report | RIF baseline tables | `RIF_BASELINES.md` | RIF report |
| `scripts/52_inh_mxf_baselines.py` | INH/MXF B1-B7 harness with marker exclusion and undefined-B4 guard | `splits/tb_v1/`, WHO, ESM-2 hotspot table | `analysis/results/tb_v1/{inh,mxf}_baselines/*` | INH/MXF baseline tables |
| `scripts/53_inh_mxf_report.py` | Render INH/MXF reports | INH/MXF baseline tables | `INH_BASELINES.md`, `MXF_BASELINES.md` | INH/MXF reports |
| `scripts/60_stage0_5_manifest.py` | Stage 0.5 protocol manifest and input hashes | `STAGE0_5_PROTOCOL.md`, ProteinGym | `analysis/results/stage0_5/run_manifest.json` | Stage 0.5 manifest |
| `scripts/61_stage0_5_score.py` | Score structural extractor vs ESM-2 on 6 ProteinGym assays | ProteinGym data, models | `stage0_5_results.json` | Stage 0.5 scores |
| `scripts/62_stage0_5_report.py` | Render the Stage 0.5 gate report | Stage 0.5 results | `STAGE0_5_REPORT.md` | Negative structural result |
| `scripts/91_call_snps_subset.py` | ENA FASTQ download, bwa alignment, haploid bcftools calling for a subset | ENA accessions, H37Rv | `data/phylogeny_local/` | Mechanics-check VCFs |
| `scripts/92_snp_distance_nj_origins.py` | SNP matrix, pairwise distance, NJ tree, Fitch origin counts | Subset VCFs | `analysis/results/phylogeny/*` | Mechanics-check origins |
| `scripts/93_variant_esm2.py` | Masked-marginal ESM-2 LLR per substitution, wild-type guard | H37Rv, frozen mutation table, ESM-2 | `analysis/results/esm2_variant/**/residue_esm2_variant.csv` | B5v variant scores |
| `scripts/94_b5v_eval.py` | RIF B5 vs B5v evaluation | B5v scores, frozen cohort | `analysis/results/esm2_variant/b5v_eval.csv` | B5v RIF table |
| `scripts/95_union_swap.py` | Full union swap B7 vs B7v (B5 replaced by B5v), paired bootstrap | B5v scores, frozen cohort | `union_swap_metrics.csv`, `union_swap_deltas.csv` | B5v union verdict |
| `scripts/96_b5v_eval_multi.py` | INH/MXF B5v evaluation with marker exclusion and power gate | B5v scores, frozen cohort | `multi_drug_b5v_metrics.csv`, `_deltas.csv`, `_coverage.json` | INH/MXF B5v |
| `scripts/97_censored_mic_matched_null.py` | Interval-censored MIC regression, censored C, matched null | B7 predictions, MIC bounds | `analysis/results/censored_stats/*` | Censored statistics |
| `scripts/98_transfer_checks.py` | RIF->RFB within-rpoB transfer; gene-agnostic S3 variant check | Frozen cohort, mutations, B5v scores | `analysis/results/transfer_checks/*` | Transfer checks |
| `scripts/99_freeze_summary.py` | Assemble the frozen summary from committed tables | All result tables | `analysis/results/FROZEN_RESULTS.md` | Frozen summary |

## Notes

- `scripts/90_mrsa_baselines.py` and `scripts/70-84` belong to the MRSA and
  BACE1 arms, which are outside the TB paper and not part of this bundle.
- Scripts are resumable where they touch the network (91) or the ESM-2 model
  (93); rerunning skips existing outputs.
