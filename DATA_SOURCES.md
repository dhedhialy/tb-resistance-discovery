# Data sources and provenance

Where every dataset used in this repository comes from, what is committed,
and what is reproducible from the public source. Raw data is deliberately
git-ignored; the small manifests next to each result record counts and
SHA-256 hashes.

| Dataset | Source | Local path | Committed? |
|---|---|---|---|
| TB phenotypes, MICs, variant calls, metadata | CRyPTIC consortium (EBI FTP `ftp.ebi.ac.uk/pub/databases/cryptic/`, Zenodo) | `data/cryptic/`, `data/metadata/` | No (raw). Frozen splits and manifests yes. |
| TB sequencing reads | ENA (sample accessions in `GENOMES.csv.gz`, column `ENA`) | `data/phylogeny_local/` | No |
| H37Rv reference | NCBI, NC_000962.3 | `reference/H37Rv.fna` | Yes |
| WHO mutation catalogue (2021, 2023, 3rd ed.) | WHO/GARC, mirrored by `oxfordmmm/tuberculosis_amr_catalogues` | `data/who/` | Normalized CSVs yes; raw GARC extracts no |
| MRSA phenotypes, features, MLST | BV-BRC data API, *S. aureus* taxon 1280, laboratory-measured only | `data/mrsa/` | No (raw). Manifests yes. |
| BACE1 activities, compounds | ChEMBL REST API, target CHEMBL4822 | `data/bace1/` | No (raw). Manifests yes. |
| ESM-2 650M weights | Meta AI, HuggingFace `facebook/esm2_t33_650M_UR50D` | HF cache | No |
| ESM-2 per-residue intolerance | Derived by this project from ESM-2 | `analysis/results/hotspot_model/` | Yes |
| ProteinGym DMS assays (Stage 0.5) | ProteinGym benchmark | `data/proteingym/` | No |
| ProteinMPNN (Stage 0.5) | Dauparas et al., cloned repository | `external/ProteinMPNN/` | No |
| Protein structures | AlphaFold DB and PDB | `data/pdb/` | PDB files via `data/pdbs.tar.gz` |
| PZA MIC (for `pncA`) | TB Portals (`tbportals.niaid.nih.gov`) | not obtained | No |

## Notes

- The TB cohort uses CRyPTIC HIGH-quality binary phenotypes and
  interval-censored MIC bounds from the frozen S1 splits in `splits/tb_v1/`
  (commit `5edec1f8`).
- WHO catalogue provenance, edition IDs and SHA-256 for the raw GARC files are
  in `data/who/CATALOGUE_PROVENANCE.md`.
- PZA MIC data were not obtained: TB Portals requires a Data Access Request,
  so the `pncA` arm is deferred.
- External assets retain their upstream terms; see `submission/README.md` for
  the attribution table and the paper draft for citations.
