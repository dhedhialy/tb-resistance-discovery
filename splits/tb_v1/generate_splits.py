#!/usr/bin/env python3
"""Freeze the TB v1 split artifacts for PRE_REGISTRATION.md.

Arm A (isolate-level, CRyPTIC MIC cohort)
  S1  leave-one-major-lineage-out (L1..L4) over all 12,287 phenotype isolates
  S3  variant-level gene-agnostic transfer: gyrA/gyrB held out, plus RIF->RFB
  S4  unseen-substitution and unseen-position folds (variant level)

Arm B (variant/residue-level, WHO catalogue)
  S2  2021 -> 2023 -> 3rd edition, with the spent-2023 set subtracted

S5 is a structure-source manifest, not a data split.

Design rules enforced here
  * Splits are built on the phenotype table, then left-joined to mutations.
    An inner join would drop wild-type isolates and inflate prevalence.
  * Every fold is grouped by SUBJID, not by isolate (232 subjects contribute
    more than one phenotype isolate; max 6).
  * Fold assignment is a stable SHA-256 of the group key, so it is
    reproducible across machines and independent of row order.
  * No WHO/curated resistance list enters Arm A features or folds. The WHO
    catalogues are used only to define Arm B labels.
  * MIC strings are kept interval-censored (`<=`, `>`); the log2 midpoint is
    a convenience column, not the label.

Outputs (splits/tb_v1/)
  s1_lineage_cohort.parquet
  s3_s4_variants.parquet
  s3_s4_cohort_mutations.parquet
  s2_residue_labels.parquet
  s2_mutation_labels.parquet
  power_table_s1.csv
  s5_structure_manifest.json
  split_manifest.json
  SHA256SUMS.txt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]

USABLE_LINEAGES = ["L1", "L2", "L3", "L4"]
DRUGS = ["AMI", "BDQ", "CFZ", "DLM", "EMB", "ETH", "INH", "KAN",
         "LEV", "LZD", "MXF", "RIF", "RFB"]
STAGE1_DRUGS = ["RIF", "RFB", "INH", "ETH", "MXF", "LEV"]
PANEL_GENES = {"eis", "embB", "gyrA", "gyrB", "inhA", "katG",
               "mmpR5", "pncA", "rpoB", "rpsL", "tap", "tlyA"}
STAGE1_GENES = {"rpoB", "katG", "inhA", "gyrA", "gyrB"}
GENE_DRUGS = {
    "rpoB": ["RIF", "RFB"],
    "katG": ["INH", "ETH"],
    "inhA": ["INH", "ETH"],
    "gyrA": ["MXF", "LEV"],
    "gyrB": ["MXF", "LEV"],
}
AA_RE = re.compile(r"^([A-Z])(\d+)([A-Z])")
LINEAGE_RE = re.compile(r"Lineage\s+(\d+)", re.IGNORECASE)
GENE_NAME_NOTE = (
    "CRyPTIC uses Rv0678 for mmpR5 and Rv1258c for tap. This freeze does not "
    "alias them; the variant table covers the 10 genes whose names match the "
    "panel. Stage 1 arms (rpoB, katG, inhA, gyrA, gyrB) are unaffected."
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_fold(key: str, k: int, seed: int) -> int:
    """Deterministic fold in [0, k) from a stable string key."""
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % k


def norm_lineage(value: object) -> str:
    if pd.isna(value):
        return "UNASSIGNED"
    m = LINEAGE_RE.search(str(value))
    return f"L{m.group(1)}" if m else "UNASSIGNED"


def to_bool(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if pd.isna(value):
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "t"}


def parse_mic(raw: object) -> tuple[float, float, float, bool]:
    """Return (lower, upper, log2_midpoint, censored) for a 2-fold MIC series."""
    s = str(raw).strip()
    if not s or s.lower() in {"na", "nan", "none", "null"}:
        return (np.nan, np.nan, np.nan, False)
    try:
        if s.startswith("<="):
            upper = float(s[2:].strip())
            lower = upper / 2.0
            censored = True
        elif s.startswith(">="):
            lower = float(s[2:].strip())
            upper = lower * 2.0
            censored = True
        elif s.startswith("<"):
            upper = float(s[1:].strip())
            lower = upper / 2.0
            censored = True
        elif s.startswith(">"):
            lower = float(s[1:].strip())
            upper = lower * 2.0
            censored = True
        else:
            lower = upper = float(s)
            censored = False
    except ValueError:
        return (np.nan, np.nan, np.nan, False)
    if not (np.isfinite(lower) and np.isfinite(upper)) or lower <= 0 or upper <= 0:
        return (np.nan, np.nan, np.nan, False)
    return (lower, upper, float(np.log2(np.sqrt(lower * upper))), censored)


def mutation_key(gene: str, mutation: str) -> tuple[str, str]:
    m = AA_RE.match(str(mutation).strip())
    if m:
        return (str(gene), f"{m.group(1)}{m.group(2)}{m.group(3)}")
    return (str(gene), str(mutation).strip())


# --------------------------------------------------------------------------- #
# cohort
# --------------------------------------------------------------------------- #
def load_cohort(pheno_path: Path, genomes_path: Path) -> pd.DataFrame:
    pheno = pd.read_csv(pheno_path, low_memory=False)
    genomes = pd.read_csv(
        genomes_path,
        usecols=["UNIQUEID", "SITEID", "SUBJID", "LINEAGE_NAME",
                 "SUBLINEAGE_NAME", "SPECIES"],
        low_memory=False,
    ).drop_duplicates("UNIQUEID")
    cohort = pheno.merge(genomes, on="UNIQUEID", how="left", validate="one_to_one")
    assert len(cohort) == len(pheno), "genome merge changed cohort row count"

    cohort["lineage"] = cohort["LINEAGE_NAME"].map(norm_lineage)
    cohort["sublineage"] = cohort["SUBLINEAGE_NAME"].fillna("UNASSIGNED")
    cohort["subject_id"] = cohort["SUBJID"].fillna(cohort["UNIQUEID"]).astype(str)

    # Subjects that appear in more than one major lineage cannot be split
    # cleanly by lineage; exclude them from S1 primary folds.
    n_lin = cohort.groupby("subject_id")["lineage"].nunique()
    mixed = set(n_lin[n_lin > 1].index)
    cohort["mixed_lineage_subject"] = cohort["subject_id"].isin(mixed)

    cohort["s1_fold"] = np.where(
        cohort["lineage"].isin(USABLE_LINEAGES) & ~cohort["mixed_lineage_subject"],
        cohort["lineage"],
        "EXCLUDED",
    )
    cohort["s1_primary"] = cohort["s1_fold"] != "EXCLUDED"
    cohort["subject_fold"] = cohort["subject_id"].map(
        lambda s: stable_fold(f"subject:{s}", 5, 42)
    )

    for drug in STAGE1_DRUGS:
        parsed = cohort[f"{drug}_MIC"].map(parse_mic)
        cohort[f"{drug}_mic_lower"] = [p[0] for p in parsed]
        cohort[f"{drug}_mic_upper"] = [p[1] for p in parsed]
        cohort[f"{drug}_log2_mid"] = [p[2] for p in parsed]
        cohort[f"{drug}_mic_censored"] = [p[3] for p in parsed]
    return cohort


def build_power_table(cohort: pd.DataFrame) -> pd.DataFrame:
    modes = {
        "PRIMARY_HIGH": {"HIGH"},
        "SENSITIVITY_HIGH_MED": {"HIGH", "MEDIUM"},
    }
    rows: list[dict] = []
    for mode, allowed in modes.items():
        for drug in DRUGS:
            bcol = f"{drug}_BINARY_PHENOTYPE"
            qcol = f"{drug}_PHENOTYPE_QUALITY"
            mcol = f"{drug}_MIC"
            if bcol not in cohort.columns:
                continue
            q = cohort[cohort[qcol].isin(allowed)] if qcol in cohort.columns else cohort
            for lineage in USABLE_LINEAGES + ["ALL"]:
                sub = q if lineage == "ALL" else q[q["s1_fold"] == lineage]
                n_r = int((sub[bcol] == "R").sum())
                n_s = int((sub[bcol] == "S").sum())
                n_i = int((sub[bcol] == "I").sum())
                n_na = int(sub[bcol].isna().sum())
                n_mic = int(sub[mcol].map(lambda x: np.isfinite(parse_mic(x)[2])).sum())
                n_cens = int(sub[mcol].map(lambda x: parse_mic(x)[3]).sum())
                powered = bool(n_r >= 50 and n_s >= 50)
                rows.append({
                    "quality_mode": mode,
                    "drug": drug,
                    "stage1": drug in STAGE1_DRUGS,
                    "scope": "overall" if lineage == "ALL" else "heldout_lineage",
                    "heldout_lineage": lineage,
                    "n_total": int(len(sub)),
                    "n_R": n_r,
                    "n_S": n_s,
                    "n_I": n_i,
                    "n_NA": n_na,
                    "n_eval": n_r + n_s,
                    "prevalence_R": round(n_r / (n_r + n_s), 4) if (n_r + n_s) else np.nan,
                    "n_mic_parsed": n_mic,
                    "n_mic_censored": n_cens,
                    "powered_50_50": powered,
                    "status": "PRIMARY" if powered else "REPORT_ONLY",
                })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# mutations
# --------------------------------------------------------------------------- #
def load_cohort_mutations(path: Path, cohort_ids: set[str],
                          genes: set[str], chunk_size: int = 2_000_000) -> pd.DataFrame:
    usecols = ["UNIQUEID", "GENE", "MUTATION", "POSITION", "AMINO_ACID_NUMBER",
               "IS_SNP", "IS_INDEL", "IN_CDS", "IN_PROMOTER",
               "IS_SYNONYMOUS", "IS_NONSYNONYMOUS"]
    parts: list[pd.DataFrame] = []
    scanned = 0
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunk_size,
                             low_memory=False):
        scanned += len(chunk)
        chunk = chunk[chunk["GENE"].isin(genes)]
        if chunk.empty:
            continue
        chunk = chunk[chunk["UNIQUEID"].isin(cohort_ids)]
        if not chunk.empty:
            parts.append(chunk)
    if not parts:
        return pd.DataFrame(columns=usecols)
    out = pd.concat(parts, ignore_index=True)
    out.attrs["rows_scanned"] = scanned
    return out


def build_variant_tables(muts: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    muts = muts.copy()
    muts["is_promoter"] = muts["IN_PROMOTER"].map(to_bool)
    muts["is_nonsynonymous"] = muts["IS_NONSYNONYMOUS"].map(to_bool)
    muts["is_coding"] = muts["is_nonsynonymous"] & ~muts["is_promoter"]
    muts["model_eligible"] = muts["is_coding"] | muts["is_promoter"]
    muts["residue_pos"] = pd.to_numeric(
        muts["AMINO_ACID_NUMBER"].where(muts["is_coding"]), errors="coerce"
    )
    muts["gene_drugs"] = muts["GENE"].map(lambda g: ",".join(GENE_DRUGS.get(g, [])))

    variants = (
        muts.groupby(["GENE", "MUTATION"], as_index=False)
        .agg(
            n_rows=("UNIQUEID", "size"),
            n_isolates=("UNIQUEID", "nunique"),
            residue_pos=("residue_pos", "first"),
            is_coding=("is_coding", "max"),
            is_promoter=("is_promoter", "max"),
            model_eligible=("model_eligible", "max"),
            gene_drugs=("gene_drugs", "first"),
        )
    )
    variants["s4_mutation_fold"] = [
        stable_fold(f"mut:{g}:{m}", 5, seed)
        for g, m in zip(variants["GENE"], variants["MUTATION"])
    ]
    variants["s4_position_fold"] = [
        stable_fold(f"pos:{g}:{int(p)}", 5, seed) if pd.notna(p) else -1
        for g, p in zip(variants["GENE"], variants["residue_pos"])
    ]
    variants["s3_role"] = np.where(
        variants["GENE"].isin(["gyrA", "gyrB"]), "TEST_HELDOUT_GENE", "TRAIN_GENE"
    )

    fold_cols = variants[["GENE", "MUTATION", "s3_role",
                          "s4_mutation_fold", "s4_position_fold"]]
    cohort_muts = muts.merge(fold_cols, on=["GENE", "MUTATION"], how="left")
    return variants, cohort_muts


# --------------------------------------------------------------------------- #
# WHO catalogue arm
# --------------------------------------------------------------------------- #
def load_who_r(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    d = d[d["pred"].astype(str).str.upper() == "R"].copy()
    d["gene"] = d["gene"].astype(str)
    d = d[d["gene"].isin(PANEL_GENES)]
    d["residue_pos"] = pd.to_numeric(d["residue_pos"], errors="coerce")
    d = d.dropna(subset=["residue_pos"])
    d["residue_pos"] = d["residue_pos"].astype(int)
    return d


def build_s2(panel: pd.DataFrame, who21: Path, who23: Path, who3: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    r21 = load_who_r(who21)
    r23 = load_who_r(who23)
    r3 = load_who_r(who3)

    k21 = {(g, p) for g, p in zip(r21["gene"], r21["residue_pos"])}
    k23 = {(g, p) for g, p in zip(r23["gene"], r23["residue_pos"])}
    k3 = {(g, p) for g, p in zip(r3["gene"], r3["residue_pos"])}

    new23 = k23 - k21
    new3 = k3 - k21
    spent = new23 & k3
    clean = new3 - spent

    res = panel[["gene", "residue_pos"]].drop_duplicates().copy()
    keys = list(zip(res["gene"], res["residue_pos"].astype(int)))
    res["in_2021_R"] = [k in k21 for k in keys]
    res["new_2023_R"] = [k in new23 for k in keys]
    res["new_3rd_R"] = [k in new3 for k in keys]
    res["spent_2023"] = [k in spent for k in keys]
    res["clean_3rd_R"] = [k in clean for k in keys]

    third = pd.read_csv(who3)
    third["gene"] = third["gene"].astype(str)
    third = third[third["gene"].isin(PANEL_GENES)].copy()
    third["pred"] = third["pred"].astype(str).str.upper()
    third["key"] = [mutation_key(g, m) for g, m in zip(third["gene"], third["mutation"])]
    k21_mut = {(g, mutation_key(g, m)[1]) for g, m in zip(r21["gene"], r21["mutation"])}
    k23_mut = {(g, mutation_key(g, m)[1]) for g, m in zip(r23["gene"], r23["mutation"])}
    third["in_2021_R"] = [k in k21_mut for k in third["key"]]
    third["spent_2023"] = [
        (k in k23_mut) and (k not in k21_mut) for k in third["key"]
    ]
    third["new_3rd_R"] = (third["pred"] == "R") & ~third["in_2021_R"]
    third["clean_3rd_R"] = third["new_3rd_R"] & ~third["spent_2023"]
    third["eval_pool"] = third["pred"].isin(["R", "S"])

    summary = {
        "panel_residues": int(len(res)),
        "train_2021_R_residues": int(res["in_2021_R"].sum()),
        "new_2023_R_residues": int(res["new_2023_R"].sum()),
        "new_3rd_R_residues": int(res["new_3rd_R"].sum()),
        "spent_2023_residues": int(res["spent_2023"].sum()),
        "clean_3rd_R_residues": int(res["clean_3rd_R"].sum()),
        "third_edition_rows": int(len(third)),
        "third_edition_R": int((third["pred"] == "R").sum()),
        "third_edition_S": int((third["pred"] == "S").sum()),
        "third_edition_U": int((third["pred"] == "U").sum()),
        "mutation_eval_pool": int(third["eval_pool"].sum()),
        "mutation_clean_positives": int(third["clean_3rd_R"].sum()),
    }
    return res, third, summary


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Freeze TB v1 splits.")
    ap.add_argument("--out-dir", type=Path, default=BASE / "splits" / "tb_v1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-mutations", action="store_true",
                    help="Skip the 1.5 GB mutation scan (debug only).")
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    pheno_path = BASE / "data/metadata/cryptic_phenotypes.csv"
    genomes_path = BASE / "data/cryptic/GENOMES.csv.gz"
    muts_path = BASE / "data/cryptic/MUTATIONS.csv.gz"
    who21 = BASE / "data/who/who_2021_mutations.csv"
    who23 = BASE / "data/who/who_2023_mutations_from_garc.csv"
    who3 = BASE / "data/who/who_third_edition.csv"
    panel_path = BASE / "analysis/results/hotspot_model/residue_hotspot_data.csv"

    print("Loading cohort ...")
    cohort = load_cohort(pheno_path, genomes_path)
    print(f"  {len(cohort)} isolates, {cohort['subject_id'].nunique()} subjects, "
          f"{int(cohort['mixed_lineage_subject'].sum())} mixed-lineage isolates")

    print("Building S1 power table ...")
    power = build_power_table(cohort)

    print("Loading panel residues and WHO catalogues ...")
    panel = pd.read_csv(panel_path, usecols=["gene", "residue_pos"]).drop_duplicates()
    s2_res, s2_mut, s2_summary = build_s2(panel, who21, who23, who3)
    print(f"  S2: {s2_summary}")

    cohort_muts = pd.DataFrame()
    variants = pd.DataFrame()
    n_scanned = 0
    if not args.skip_mutations:
        print("Scanning mutation matrix (1.5 GB) ...")
        ids = set(cohort["UNIQUEID"].astype(str))
        muts = load_cohort_mutations(muts_path, ids, PANEL_GENES)
        n_scanned = int(muts.attrs.get("rows_scanned", 0))
        print(f"  scanned {n_scanned:,} rows; kept {len(muts):,} cohort rows")
        variants, cohort_muts = build_variant_tables(muts, args.seed)

    print("Writing artifacts ...")
    s1_path = out / "s1_lineage_cohort.parquet"
    cohort.to_parquet(s1_path, index=False)

    power_path = out / "power_table_s1.csv"
    power.to_csv(power_path, index=False)

    s2_res_path = out / "s2_residue_labels.parquet"
    s2_mut_path = out / "s2_mutation_labels.parquet"
    s2_res.to_parquet(s2_res_path, index=False)
    s2_mut.to_parquet(s2_mut_path, index=False)

    variant_path = out / "s3_s4_variants.parquet"
    cohort_mut_path = out / "s3_s4_cohort_mutations.parquet"
    if not variants.empty:
        variants.to_parquet(variant_path, index=False)
        cohort_muts.to_parquet(cohort_mut_path, index=False)
    else:
        variant_path.write_text("")
        cohort_mut_path.write_text("")

    s5 = {
        "note": "Structure-source manifest. AlphaFold models are NOT present "
                "in this checkout; only the two co-crystals are local.",
        "cocrystals": {
            "5UHB": {"path": "data/pdb/crystal/5UHB.pdb",
                     "protein": "rpoB", "ligand": "rifampicin"},
            "5BS8": {"path": "data/pdb/crystal/5BS8.pdb",
                     "protein": "gyrA", "ligand": "moxifloxacin"},
        },
        "cocrystal_sha256": {
            "5UHB": sha256_file(BASE / "data/pdb/crystal/5UHB.pdb"),
            "5BS8": sha256_file(BASE / "data/pdb/crystal/5BS8.pdb"),
        },
        "alphafold": {
            "status": "PENDING",
            "required_for": sorted(STAGE1_GENES),
            "source": "AlphaFold DB or local ESMFold (weights cached)",
            "rule": "fetch/generate before Stage 1 structure features; hash the "
                    "exact model files in this manifest",
        },
        "pocket_rules": [
            "pockets derived from apo/AF structures only",
            "no curated resistance-residue lists",
            "query residue self-excluded from every distance feature",
            "ligand-defined pockets used only in the separate structure-blind "
            "test on 5UHB/5BS8, never as a training feature",
        ],
    }
    s5_path = out / "s5_structure_manifest.json"
    s5_path.write_text(json.dumps(s5, indent=2), encoding="utf-8")

    artifacts = {
        "s1_lineage_cohort.parquet": s1_path,
        "power_table_s1.csv": power_path,
        "s2_residue_labels.parquet": s2_res_path,
        "s2_mutation_labels.parquet": s2_mut_path,
        "s3_s4_variants.parquet": variant_path,
        "s3_s4_cohort_mutations.parquet": cohort_mut_path,
        "s5_structure_manifest.json": s5_path,
    }
    manifest = {
        "protocol": "PRE_REGISTRATION.md",
        "seed": args.seed,
        "gene_name_note": GENE_NAME_NOTE,
        "inputs": {
            str(p.relative_to(BASE)): sha256_file(p)
            for p in [pheno_path, genomes_path, muts_path, who21, who23, who3, panel_path]
        },
        "cohort": {
            "n_isolates": int(len(cohort)),
            "n_subjects": int(cohort["subject_id"].nunique()),
            "n_multi_isolate_subjects": int(
                (cohort.groupby("subject_id").size() > 1).sum()
            ),
            "n_mixed_lineage_isolates": int(cohort["mixed_lineage_subject"].sum()),
            "lineage_counts": cohort["lineage"].value_counts().to_dict(),
            "s1_fold_counts": cohort["s1_fold"].value_counts().to_dict(),
        },
        "s1": {
            "usable_lineages": USABLE_LINEAGES,
            "folds": "leave-one-lineage-out; fold label = held-out lineage",
            "grouping": "SUBJID",
            "power_rule": ">=50 R and >=50 S per fold per drug",
        },
        "s2": s2_summary,
        "s3": {
            "unit": "variant (GENE, MUTATION)",
            "heldout_genes": ["gyrA", "gyrB"],
            "drug_transfer": "RIF -> RFB within rpoB",
        },
        "s4": {
            "unit": "variant (GENE, MUTATION)",
            "folds": 5,
            "mutation_fold": "SHA-256 of gene:mutation",
            "position_fold": "SHA-256 of gene:residue_pos",
        },
        "s5": "see s5_structure_manifest.json",
        "mutation_scan": {
            "rows_scanned": n_scanned,
            "cohort_mutation_rows": int(len(cohort_muts)),
            "unique_variants": int(len(variants)),
            "n_isolates_with_any_panel_variant": int(cohort_muts["UNIQUEID"].nunique()),
            "n_isolates_no_panel_variant": int(len(cohort) - cohort_muts["UNIQUEID"].nunique()),
            "per_gene_variant_counts": {
                gene: {
                    "n_isolates_with_nonsynonymous_variant": int(
                        cohort_muts.loc[
                            (cohort_muts["GENE"] == gene) & cohort_muts["is_coding"],
                            "UNIQUEID",
                        ].nunique()
                    ),
                    "n_isolates_without_nonsynonymous_variant": int(
                        len(cohort)
                        - cohort_muts.loc[
                            (cohort_muts["GENE"] == gene) & cohort_muts["is_coding"],
                            "UNIQUEID",
                        ].nunique()
                    ),
                    "n_isolates_with_promoter_variant": int(
                        cohort_muts.loc[
                            (cohort_muts["GENE"] == gene) & cohort_muts["is_promoter"],
                            "UNIQUEID",
                        ].nunique()
                    ),
                }
                for gene in sorted(PANEL_GENES)
            },
            "near_universal_variants": (
                variants.sort_values("n_isolates", ascending=False)
                .head(10)[["GENE", "MUTATION", "n_isolates", "is_coding", "is_promoter"]]
                .to_dict("records")
                if not variants.empty else []
            ),
            "note": (
                "CRyPTIC's mutation matrix contains near-universal lineage-marking "
                "nonsynonymous variants (e.g. gyrA E21Q/S95T/G668D). Gene-level "
                "'any mutation' features are lineage proxies and are banned; only "
                "specific variants enter the model. 'Wild type' here means no "
                "nonsynonymous variant at that gene, not no variant anywhere."
            ),
        },
        "artifacts": {name: sha256_file(p) for name, p in artifacts.items()},
    }
    manifest_path = out / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    sums = [f"{sha256_file(p)}  {p.name}" for p in artifacts.values()]
    sums.append(f"{sha256_file(manifest_path)}  {manifest_path.name}")
    (out / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"Wrote {out}/SHA256SUMS.txt")


if __name__ == "__main__":
    main()
