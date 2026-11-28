"""Freeze the Stage 0.5 inputs and protocol before any benchmark score is computed.

Writes analysis/results/stage0_5/run_manifest.json with SHA-256 hashes for the
protocol, ProteinGym metadata, DMS tables, structures, ProteinMPNN weights and
the local ESM-2 snapshot. The scoring script refuses to run if any hash drifts.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy
import torch
import transformers

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "results", "stage0_5")
os.makedirs(OUT, exist_ok=True)

ASSAYS = [
    "ESTA_BACSU_Nutschel_2020",
    "NUSG_MYCTU_Tsuboyama_2023_2MI6",
    "BLAT_ECOLX_Stiffler_2015",
    "AMIE_PSEAE_Wrenbeck_2017",
    "PTEN_HUMAN_Matreyek_2021",
    "CCR5_HUMAN_Gill_2023",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record(path):
    return {"path": os.path.relpath(path, ROOT), "sha256": sha256(path), "bytes": os.path.getsize(path)}


def git_commit(path):
    try:
        return subprocess.check_output(
            ["git", "-C", path, "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    path = os.path.join(OUT, "run_manifest.json")
    if os.path.exists(path) and not args.force:
        with open(path) as f:
            existing = json.load(f)
        if existing.get("scores_computed"):
            raise SystemExit(
                "Refusing to overwrite a manifest with scores; use --force only "
                "if you intend to re-freeze and re-score from scratch."
            )

    meta_path = os.path.join(ROOT, "data", "proteingym", "DMS_substitutions.csv")
    meta = pd.read_csv(meta_path).set_index("DMS_id")

    esm_base = os.path.expanduser(
        "~/.cache/huggingface/hub/models--facebook--esm2_t33_650M_UR50D"
    )
    esm_files = {}
    for root, _, files in os.walk(esm_base):
        for f in files:
            if f in ("config.json", "model.safetensors", "tokenizer_config.json", "vocab.txt"):
                p = os.path.join(root, f)
                esm_files[os.path.relpath(p, esm_base)] = record(p)

    assays = {}
    for i, assay in enumerate(ASSAYS):
        row = meta.loc[assay]
        dms = os.path.join(
            ROOT, "data", "proteingym", "DMS_ProteinGym_substitutions", f"{assay}.csv"
        )
        pdb = os.path.join(
            ROOT, "data", "proteingym", "ProteinGym_AF2_structures", row.pdb_file
        )
        d = pd.read_csv(dms)
        n_single = int(d.mutant.str.fullmatch(r"[A-Z]\d+[A-Z]", na=False).sum())
        assays[assay] = {
            "index": i,
            "uniprot": row.UniProt_ID,
            "seq_len": int(row.seq_len),
            "coarse_selection_type": row.coarse_selection_type,
            "selection_type": row.selection_type,
            "raw_DMS_directionality": int(row.raw_DMS_directionality),
            "raw_DMS_phenotype_name": row.raw_DMS_phenotype_name,
            "n_single_mutants": n_single,
            "dms_csv": record(dms),
            "pdb": record(pdb),
        }

    manifest = {
        "stage": "0.5",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scores_computed": False,
        "protocol": record(os.path.join(ROOT, "STAGE0_5_PROTOCOL.md")),
        "assay_list": ASSAYS,
        "assays": assays,
        "inputs": {
            "proteingym_metadata": record(meta_path),
            "dms_zip": record(
                os.path.join(ROOT, "data", "proteingym", "DMS_ProteinGym_substitutions.zip")
            ),
            "structures_zip": record(
                os.path.join(ROOT, "data", "proteingym", "ProteinGym_AF2_structures.zip")
            ),
            "proteinmpnn": {
                "repo": "https://github.com/dauparas/ProteinMPNN",
                "commit": git_commit(os.path.join(ROOT, "external", "ProteinMPNN")),
                "weight": record(
                    os.path.join(
                        ROOT, "external", "ProteinMPNN", "vanilla_model_weights", "v_48_020.pt"
                    )
                ),
            },
            "esm2": {
                "repo": "facebook/esm2_t33_650M_UR50D",
                "snapshot": os.path.basename(esm_base),
                "files": esm_files,
            },
        },
        "software": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
    }

    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote {path}")
    print(f"Protocol SHA-256: {manifest['protocol']['sha256']}")
    for assay, a in assays.items():
        print(f"{assay}: {a['n_single_mutants']} single mutants, {a['seq_len']} aa")


if __name__ == "__main__":
    main()
