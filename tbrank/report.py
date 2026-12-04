"""Write ranked results as CSV, JSON, and a human-readable Markdown report."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import pandas as pd

from . import __version__
from .classify import CATEGORIES
from .evidence import EvidenceBundle


def write_outputs(
    df: pd.DataFrame,
    out_prefix: Path,
    bundle: EvidenceBundle,
    input_desc: str,
) -> List[Path]:
    written = []
    csv_path = Path(f"{out_prefix}.csv")
    json_path = Path(f"{out_prefix}.json")
    md_path = Path(f"{out_prefix}.md")

    df.to_csv(csv_path, index=False)
    written.append(csv_path)

    counts = df["evidence_category"].value_counts().to_dict() if len(df) else {}
    payload = {
        "tool": {"name": "tbrank", "version": __version__},
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input": input_desc,
        "n_results": int(len(df)),
        "category_counts": {c: int(counts.get(c, 0)) for c in CATEGORIES},
        "model_card": bundle.model_card,
        "provenance": bundle.provenance,
        "results": df.where(pd.notna(df), None).to_dict(orient="records"),
    }
    with open(json_path, "w") as fh:
        json.dump(payload, fh, indent=2, default=str)
    written.append(json_path)

    md_path.write_text(_render_md(df, payload, bundle))
    written.append(md_path)
    return written


def _render_md(df: pd.DataFrame, payload: dict, bundle: EvidenceBundle) -> str:
    mc = bundle.model_card
    oof = mc["oof_performance"]["full_model"]
    lines = [
        "# tbrank - ranked resistance-mutation evidence",
        "",
        f"- Generated: {payload['generated_at']} (tbrank v{__version__})",
        f"- Input: {payload['input']}",
        f"- Results: {payload['n_results']} mutations",
        "",
        "## Evidence categories",
        "",
        "| category | n | meaning |",
        "|---|---|---|",
    ]
    n_iso = mc["claim_checks"]["overlap_check"]["n_cryptic_validation_isolates"]
    meanings = {
        "known": "WHO 2023 mutation catalogue (Resistance or Susceptibility classification)",
        "externally_supported": f"FDR-significant association in {n_iso:,} CRyPTIC isolates, direction consistent",
        "model_prioritized": "on the EFM 305-mutation watchlist; not externally confirmed",
        "unresolved": "insufficient or inconsistent evidence",
    }
    for cat in CATEGORIES:
        lines.append(f"| {cat} | {payload['category_counts'][cat]} | {meanings[cat]} |")

    lines += [
        "",
        "## Model card (audited numbers)",
        "",
        f"Source: `{mc['source_files']['rigorous_metrics']}` "
        f"(pre-registered protocol `{mc['protocol']}`; regenerate with `scripts/19_rigorous_eval.py`).",
        "",
        f"- Labels: {mc['n_positives_who_only']} WHO-only positives / {mc['n_residues']} residues "
        f"(label SHA-256 `{mc['labels_sha256'][:16]}...`)",
        f"- Homoplasy genomes: {mc['n_homoplasy_genomes']} "
        f"({mc['claim_checks']['overlap_check']['n_homoplasy_vcf_genomes']} VCF + "
        f"{mc['claim_checks']['overlap_check']['n_homoplasy_assemblies']} assemblies); "
        f"CRyPTIC validation isolates: "
        f"{mc['claim_checks']['overlap_check']['n_cryptic_validation_isolates']:,}",
        f"- Out-of-fold performance: AUROC {oof['pooled_auroc']:.3f} "
        f"[{oof['auroc_ci95'][0]:.3f}-{oof['auroc_ci95'][1]:.3f}], "
        f"AUPRC {oof['pooled_auprc']:.3f} "
        f"[{oof['auprc_ci95'][0]:.3f}-{oof['auprc_ci95'][1]:.3f}] "
        f"(random AUPRC {oof['random_auprc']:.4f})",
        f"- Permutation p={mc['significance']['permutation_test']['p_value']:.4f}; "
        f"matched-null p={mc['significance']['matched_null']['p_value']:.4f} "
        f"(**fails** the pre-registered 0.05 threshold)",
        f"- Scope: {mc['defensible_claim']}",
        "",
        "## Caveats (apply to every result)",
        "",
    ]
    for i, c in enumerate(mc["caveats"], 1):
        lines.append(f"{i}. {c}")

    lines += [
        "",
        "## Results",
        "",
        "| rank | mutation | category | emergence | detail |",
        "|---|---|---|---|---|",
    ]
    for _, r in df.iterrows():
        name = f"{r['gene']} {r['mutation']}" if r["gene"] else str(r["query"])
        ems = f"{r['emergence_score']:.3f}" if pd.notna(r["emergence_score"]) else "-"
        detail = str(r["evidence_detail"]).replace("|", "/")
        lines.append(f"| {r['rank']} | {name} | {r['evidence_category']} | {ems} | {detail} |")

    lines += [
        "",
        "---",
        "Full per-mutation evidence (carrier counts, q-values, homoplasy, provenance) "
        "is in the sibling `.csv` and `.json` outputs. Data provenance: `tbrank provenance`.",
        "",
    ]
    return "\n".join(lines)


def print_summary(df: pd.DataFrame, written: Optional[List[Path]] = None) -> None:
    if df.empty:
        print("No results.")
        return
    counts = df["evidence_category"].value_counts().to_dict()
    print(f"\n{'rank':>4}  {'mutation':<16} {'category':<22} detail")
    print("-" * 100)
    for _, r in df.iterrows():
        name = f"{r['gene']}_{r['mutation']}" if r["gene"] else str(r["query"])
        print(f"{r['rank']:>4}  {name:<16} {r['evidence_category']:<22} {r['evidence_detail'][:70]}")
    print("\nCategory counts: " + ", ".join(f"{c}={counts.get(c, 0)}" for c in CATEGORIES))
    if written:
        print("Wrote: " + ", ".join(str(p) for p in written))
