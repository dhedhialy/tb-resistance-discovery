#!/usr/bin/env python3
"""Build the deterministic Davidson submission archive.

Contents: manuscript PDF + LaTeX, figures, bundle docs, frozen summary,
protocols, and the TB analysis code (also concatenated into CODE_LISTING.txt
as required by the Davidson code-format rule).

The zip is deterministic: sorted members, fixed timestamps, fixed
compression. The SHA-256 of the archive and of each member is recorded in
submission/ARCHIVE_MANIFEST.json.

Usage:
  python3 scripts/102_build_archive.py
"""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
SUB = BASE / "submission"
ARCHIVE = SUB / "TB_Davison_Submission.zip"
LISTING = SUB / "CODE_LISTING.txt"
MANIFEST = SUB / "ARCHIVE_MANIFEST.json"

SCRIPTS = [
    "splits/tb_v1/generate_splits.py",
    "scripts/50_rif_baselines.py",
    "scripts/51_rif_baseline_report.py",
    "scripts/52_inh_mxf_baselines.py",
    "scripts/53_inh_mxf_report.py",
    "scripts/60_stage0_5_manifest.py",
    "scripts/61_stage0_5_score.py",
    "scripts/62_stage0_5_report.py",
    "scripts/91_call_snps_subset.py",
    "scripts/92_snp_distance_nj_origins.py",
    "scripts/93_variant_esm2.py",
    "scripts/94_b5v_eval.py",
    "scripts/95_union_swap.py",
    "scripts/96_b5v_eval_multi.py",
    "scripts/97_censored_mic_matched_null.py",
    "scripts/98_transfer_checks.py",
    "scripts/99_freeze_summary.py",
    "scripts/100_tb_figures.py",
    "scripts/101_manuscript_tables.py",
    "scripts/102_build_archive.py",
]

DOCS = [
    "submission/README.md",
    "submission/SCRIPT_INDEX.md",
    "submission/CODE_LISTING.txt",
    "submission/TB_Davison_Manuscript.pdf",
    "submission/manuscript/main.tex",
    "submission/manuscript/tables/tab_baselines.tex",
    "submission/manuscript/tables/tab_b7_folds.tex",
    "submission/manuscript/tables/tab_power.tex",
    "submission/manuscript/tables/tab_b5v.tex",
    "submission/manuscript/tables/tab_censored.tex",
    "submission/manuscript/tables/tab_transfer.tex",
    "submission/manuscript/tables/tab_s3.tex",
    "submission/figures/fig1_workflow.pdf",
    "submission/figures/fig2_quantitative.pdf",
    "submission/figures/fig3_findings.pdf",
    "PAPER_DRAFT.md",
    "analysis/results/FROZEN_RESULTS.md",
    "PRE_REGISTRATION.md",
    "INH_MXF_AMENDMENT.md",
    "PHYLO_HOMOPLASY_AMENDMENT.md",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_listing() -> None:
    parts = [
        "TB resistance paper -- code listing",
        "==================================",
        "",
        "Index: every file below is the author's own code. External libraries",
        "and datasets are listed in submission/README.md and are not included.",
        "",
    ]
    for rel in SCRIPTS:
        parts.append(f"{'-' * 70}")
        parts.append(f"FILE: {rel}")
        parts.append(f"{'-' * 70}")
        parts.append((BASE / rel).read_text(encoding="utf-8").rstrip())
        parts.append("")
    LISTING.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> int:
    # Final manuscript copy.
    shutil.copyfile(SUB / "manuscript" / "main.pdf",
                    SUB / "TB_Davison_Manuscript.pdf")
    write_listing()

    members = sorted(set(DOCS))
    missing = [m for m in members if not (BASE / m).exists()]
    if missing:
        raise SystemExit(f"missing archive members: {missing}")

    with zipfile.ZipFile(ARCHIVE, "w", zipfile.ZIP_DEFLATED,
                         compresslevel=9) as z:
        for rel in members:
            info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, (BASE / rel).read_bytes())

    manifest = {
        "archive": str(ARCHIVE.relative_to(BASE)),
        "archive_sha256": sha256(ARCHIVE),
        "members": {m: sha256(BASE / m) for m in members},
        "note": "Deterministic zip: sorted members, fixed timestamps.",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {ARCHIVE.relative_to(BASE)} ({len(members)} members)")
    print(f"SHA-256 {manifest['archive_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
