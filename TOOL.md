# tbrank - reproducible ranking of TB resistance mutations

`tbrank` turns the research pipeline in this repository into a usable tool:
you give it mutations (or a VCF), it returns a ranked table with an evidence
category, supporting evidence, uncertainty, and the caveats that apply to
every claim the pipeline can currently defend.

It does **not** retrain or re-score anything at query time. Every number it
reports comes from a frozen evidence bundle built from the audited analysis
outputs (`analysis/results/...`), with SHA-256 provenance for every input
file. The audited model performance and its failures are printed in every
report - see [Model card](#model-card-audited-numbers) below.

## Install

```bash
cd tb-resistance-discovery
pip install -e .          # runtime: python>=3.9, pandas
pip install -e '.[dev]'   # adds pytest
```

Or run without installing: `python3 -m tbrank.cli ...`

## Quickstart

```bash
# rank a handful of mutations
tbrank rank "rpoB S450L" "gyrB Q538L" "inhA I194T" -o results

# rank the bundled sample (covers all four evidence categories)
tbrank rank --file examples/sample_mutations.txt -o sample_results

# map a VCF (SNVs in the 12-gene panel -> AA substitutions) and rank those
tbrank rank --vcf examples/sample.vcf -o vcf_results

# rank the full EFM 305-mutation watchlist
tbrank watchlist --top 50 -o watchlist

# verify the evidence bundle has not drifted
tbrank provenance --verify
```

Each `rank`/`watchlist` run writes three downloadable files:
`PREFIX.csv` (flat per-mutation evidence), `PREFIX.json` (same records plus
the model card and provenance), and `PREFIX.md` (human-readable report).

## Input formats

- Mutations as arguments or a text file, one per line: `GENE MUTATION`
  (`rpoB S450L`, `rpoB_S450L`, `rrs A1401G`; the gene may be omitted when the
  substitution is unique across the evidence tables).
- VCF / VCF.gz: single-nucleotide variants inside panel-gene CDSs are mapped
  to amino-acid substitutions against the H37Rv reference (`reference/`).
  Indels, MNPs, multi-allelic sites, intergenic and non-panel variants, and
  codons hit by more than one SNV in the same VCF are skipped and counted in
  the printed mapping stats - they are out of scope for the model.

## Evidence categories

Assigned by this decision tree (first match wins; implemented and unit-tested
in `tbrank/classify.py`):

| # | Condition | Category |
|---|---|---|
| 1 | WHO 2023 catalogue, pred **R** | `known` (resistance-associated) |
| 2 | WHO 2023 catalogue, pred **S** | `known` (susceptibility-associated - **not** a resistance mutation) |
| 3 | CRyPTIC FDR q<0.05, >=50% of carriers resistant | `externally_supported` |
| 4 | CRyPTIC FDR q<0.05, direction inconsistent (<50% R) | `unresolved` |
| 5 | WHO 2023 catalogue, pred **U** (Uncertain) | `unresolved` |
| 6 | On the EFM 305-mutation watchlist | `model_prioritized` |
| 7 | Scored by EFM below the watchlist cutoff | `unresolved` |
| 8 | Outside the model scope (non-panel gene / not SNV-accessible) | `unresolved` |

Supporting columns per mutation: WHO classification and drug(s), CRyPTIC
carrier/phenotype counts, resistance fraction, odds ratio, q-value, the EFM
emergence and residue-hotspot scores, homoplasy counts, the pipeline tier,
and a `caveats` field with everything that weakens that specific row.

## Model card (audited numbers)

Printed in full in every `.md`/`.json` output and sourced verbatim from
`analysis/results/rigorous/rigorous_metrics.json` (pre-registered protocol:
`PROTOCOL.md`, generator: `scripts/19_rigorous_eval.py`):

- 27 WHO-only positive residues / 6,350; homoplasy from 1,037 genomes
  (117 VCF + 920 assemblies); CRyPTIC validation over 12,287 isolates.
- Out-of-fold: AUROC 0.865 [0.770-0.953], AUPRC 0.469 [0.275-0.664]
  (random AUPRC 0.0043).
- Unmatched permutation p=0.0050; **matched null p=0.0995 - fails** the
  pre-registered threshold.
- Docking is **not** calibrated (separation AUROC 0.50 [0.28-0.72] on
  17 resistant vs 11 matched controls) and is therefore excluded from
  tbrank evidence entirely.
- Defensible claim: the model forecasts new substitutions at already-known
  resistance codons (the same-codon rule alone recovers 70.8% of the
  published novel top-24); it does not establish new resistance positions
  or mechanisms.

Every one of these numbers is reproduced in `tbrank/data/evidence/model_card.json`
by `tbrank build-bundle`, so headline figures cannot drift from the audited
analysis. Legacy in-sample figures (e.g. "all 32 positives in the top 32")
were training fit and are deliberately **not** surfaced by this tool.

## Data provenance

`tbrank/data/evidence/` is the frozen bundle:

| File | Built from | What it holds |
|---|---|---|
| `who_catalogue.csv` | `data/who/who_2023_mutations.csv` | normalized WHO 2023 entries (R/S/U, protein-style substitutions) |
| `cryptic_evidence.csv` | `cryptic_tiered_validation.csv` + `cryptic_fdr_analysis.csv` (script 08) | per-watchlist-mutation CRyPTIC stats and tiers |
| `mutation_scores.csv` | `master_dataset.csv` (script 18) | EFM scores for all 40,990 SNV-accessible substitutions |
| `model_card.json` | `rigorous_metrics.json` (19) + `docking_controls.json` (20) | audited performance, caveats |
| `provenance.json` | - | SHA-256 of every source and bundle file, repo commit, counts |

Rebuild after regenerating pipeline outputs:

```bash
tbrank build-bundle --repo .
tbrank provenance --verify
```

## Reproducing the full pipeline

`tbrank` consumes the pipeline's frozen outputs; regenerating them from
scratch is the numbered script workflow documented in `README.md` and
governed by the pre-registered `PROTOCOL.md`
(`01_download_data.py` -> `15e_compute_homoplasy_v4.py` -> `04b`-`04e` ->
`08_cryptic_validation_full.py` -> `19_rigorous_eval.py` -> `20_docking_controls.py`).
Environment: `environment.yml` (conda) or `requirements.txt`; note the
pipeline additionally needs `xgboost` (Stage 2 models) and the AutoDock Vina
binary for the docking scripts - neither is required by `tbrank` itself.

## Scope and limitations

- Single-nucleotide amino-acid substitutions only; indels, promoter and
  rRNA entries are catalogue-lookup only (no model score).
- 12-gene panel; genes outside it report catalogue evidence only.
- "Externally supported" rests on CRyPTIC isolates that overlap the homoplasy
  feature set by 41.9%; see the contamination caveat in every report.
- This tool prioritizes evidence for research use. It is not a clinical
  diagnostic device.

## Development

```bash
python3 -m pytest tests/ -q
```

Layout: `tbrank/classify.py` (decision tree), `tbrank/evidence.py` (bundle
loading), `tbrank/vcf.py` (VCF -> AA mapping), `tbrank/report.py` (outputs),
`tbrank/build_bundle.py` (bundle regeneration), `tbrank/cli.py` (entry point).
Sample inputs and expected outputs: `examples/`.
