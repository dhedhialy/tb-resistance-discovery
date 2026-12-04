"""Regenerate the frozen evidence bundle from the audited analysis outputs.

Run:  tbrank build-bundle --repo /path/to/tb-resistance-discovery

Inputs (must exist, all produced by the numbered pipeline scripts):
  data/who/who_2023_mutations.csv                      pinned WHO 2023 catalogue
  analysis/results/forecasting/cryptic_tiered_validation.csv   (script 08)
  analysis/results/forecasting/cryptic_fdr_analysis.csv        (script 08)
  analysis/results/master_dataset.csv                          (script 18)
  analysis/results/rigorous/rigorous_metrics.json              (script 19)
  analysis/results/rigorous/docking_controls.json              (script 20)
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

EVIDENCE_FILES = (
    "who_catalogue.csv",
    "cryptic_evidence.csv",
    "mutation_scores.csv",
    "model_card.json",
    "provenance.json",
)

SLIM_SCORE_COLS = [
    "gene",
    "residue_pos",
    "wt_aa",
    "mut_aa",
    "mutation",
    "hotspot_probability",
    "emergence_score",
    "on_watchlist",
    "overall_rank",
    "drug_proximity",
    "homoplasy_count",
    "homoplasy_alleles",
    "n_carriers",
    "tier",
    "label",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit(repo: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown"


def build_who(src: Path, out: Path) -> dict:
    who = pd.read_csv(src, dtype=str)
    raw_rows = len(who)
    who["gene"] = who["gene"].str.lstrip("^")
    who["gene"] = who["gene"].replace({"Rv0678": "mmpR5"})
    who = who[who["pred"].isin(["R", "S", "U"])].copy()
    short = who["mutation"].str.match(r"^[A-Za-z*]\d+[A-Za-z*]$")
    n_protein_style = int(short.sum())
    who = who[short].copy()
    who["mutation"] = who["mutation"].str.upper()
    prio = {"R": 0, "S": 1, "U": 2}
    who["prio"] = who["pred"].map(prio)

    def _drugs(vals: set) -> str:
        parts = set()
        for v in vals:
            for p in str(v).split(";"):
                parts.add(p.strip())
        return ";".join(sorted(parts))

    agg = who.groupby(["gene", "mutation"], as_index=False).agg(
        pred=("pred", lambda s: s.loc[s.map(prio).idxmin()]),
        drugs=("drug", _drugs),
        n_catalogue_rows=("pred", "size"),
    )
    agg = agg.rename(columns={"drugs": "drug"})
    agg.to_csv(out, index=False)
    return {
        "raw_rows": raw_rows,
        "protein_style_rows_kept": n_protein_style,
        "unique_gene_mutation": int(len(agg)),
        "pred_counts": agg["pred"].value_counts().to_dict(),
        "note": (
            "DNA-level, indel and compound catalogue entries are out of scope for this tool "
            "and are dropped; gene '^Rv0678' normalised to 'mmpR5'; conflicting predictions "
            "for the same (gene, mutation) resolved R > S > U."
        ),
    }


def build_cryptic(fdr_src: Path, tiered_src: Path, out: Path) -> dict:
    tv = pd.read_csv(tiered_src)
    fdr = pd.read_csv(fdr_src)
    sig = set(
        zip(
            fdr.loc[fdr["significant_fdr"] == True, "gene"],  # noqa: E712
            fdr.loc[fdr["significant_fdr"] == True, "mutation"],  # noqa: E712
        )
    )
    tv["significant_fdr"] = [
        (g, m) in sig for g, m in zip(tv["gene"], tv["mutation"])
    ]
    n_sig_by_q = int((tv["pvalue_fdr"] < 0.05).sum())
    assert n_sig_by_q == int(tv["significant_fdr"].sum()) == len(sig), (
        f"FDR-significant set mismatch: q<0.05 gives {n_sig_by_q}, "
        f"flag gives {int(tv['significant_fdr'].sum())}, fdr file has {len(sig)}"
    )
    tv.to_csv(out, index=False)
    return {
        "rows": int(len(tv)),
        "fdr_significant": int(tv["significant_fdr"].sum()),
        "tier_counts": {str(k): int(v) for k, v in tv["tier"].value_counts().sort_index().items()},
    }


def build_scores(src: Path, out: Path) -> dict:
    df = pd.read_csv(src, usecols=SLIM_SCORE_COLS, low_memory=False)
    df.to_csv(out, index=False, float_format="%.6g")
    wl = df[df["on_watchlist"] == 1]
    return {
        "rows": int(len(df)),
        "genes": sorted(df["gene"].dropna().unique().tolist()),
        "n_residues": int(df.groupby(["gene", "residue_pos"]).ngroups),
        "watchlist_rows": int(len(wl)),
        "watchlist_mutations": int(wl.groupby(["gene", "mutation"]).ngroups),
        "watchlist_min_emergence": float(wl["emergence_score"].min()),
    }


def build_model_card(rig_src: Path, dock_src: Path) -> dict:
    rig = json.loads(rig_src.read_text())
    dock = json.loads(dock_src.read_text())
    ov = rig["overlap_check"]
    perm = rig["permutation_test"]
    null = rig["matched_null"]
    oof = rig["full_model"]
    same = rig["same_codon_rule"]
    n_homoplasy_genomes = ov["n_homoplasy_vcf_genomes"] + ov["n_homoplasy_assemblies"]
    return {
        "protocol": rig["protocol"],
        "source_files": {
            "rigorous_metrics": "analysis/results/rigorous/rigorous_metrics.json",
            "docking_controls": "analysis/results/rigorous/docking_controls.json",
        },
        "n_residues": rig["n_residues"],
        "n_positives_who_only": rig["n_positives_who_only"],
        "labels_sha256": rig["labels_sha256"],
        "folds": rig["folds"],
        "n_homoplasy_genomes": n_homoplasy_genomes,
        "oof_performance": {
            "full_model": oof,
            "homoplasy_only": rig["homoplasy_only"],
            "pocket_distance_only": rig["pocket_distance_only"],
        },
        "significance": {"permutation_test": perm, "matched_null": null},
        "claim_checks": {
            "who_positives_in_oof_top32": oof["who_positives_in_topK"]["top_32"],
            "same_codon_rule": same,
            "overlap_check": ov,
        },
        "docking_calibration": {
            "auroc": dock["auroc"],
            "ci95": dock["ci95"],
            "verdict": dock["verdict"],
        },
        "success_criteria": rig["success_criteria"],
        "defensible_claim": (
            "the model forecasts new substitutions at already-known resistance codons; "
            "it does not establish new resistance positions or mechanisms"
        ),
        "caveats": [
            f"Pre-registered matched-null test fails (p={null['p_value']:.4f} > 0.05; "
            f"gene x homoplasy-decile matched, {null['n_permutations']} permutations). "
            "Model-prioritized scores are hypothesis-generating, not independently significant.",
            f"Validation contamination: {ov['n_normalised_overlap']}/{ov['n_homoplasy_vcf_genomes']} "
            f"homoplasy VCF genomes ({ov['pct_vcf_overlap']}%) overlap the CRyPTIC validation "
            "isolates, so 'externally supported' evidence is not fully independent of the "
            "homoplasy features.",
            f"Docking is not calibrated as structural support: separation AUROC "
            f"{dock['auroc']:.2f} [{dock['ci95'][0]:.2f}-{dock['ci95'][1]:.2f}] on "
            f"{dock['n_resistant']} known-resistant vs {dock['n_control']} matched controls. "
            "Docking scores are therefore excluded from tbrank evidence.",
            f"Same-codon rule recovers {same['pct_at_known_who_codon']}% of the published novel "
            "top-24 candidates; most 'novel' substitutions are new variants at known codons.",
            f"Out-of-fold performance is the audited headline: AUROC {oof['pooled_auroc']:.3f} "
            f"[{oof['auroc_ci95'][0]:.3f}-{oof['auroc_ci95'][1]:.3f}], AUPRC "
            f"{oof['pooled_auprc']:.3f} [{oof['auprc_ci95'][0]:.3f}-{oof['auprc_ci95'][1]:.3f}] "
            f"vs random {oof['random_auprc']:.4f}. In-sample 'all 32 in top-32' rankings were "
            "training fit and are withdrawn.",
            "Scope: single-nucleotide substitutions in the 12-gene panel, scored against the "
            "H37Rv reference; indels, promoter variants and within-codon compound SNVs are "
            "out of scope for model scores.",
        ],
    }


def build_bundle(repo: Path, out_dir: Path) -> dict:
    repo = Path(repo)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    srcs = {
        "who": repo / "data/who/who_2023_mutations.csv",
        "fdr": repo / "analysis/results/forecasting/cryptic_fdr_analysis.csv",
        "tiered": repo / "analysis/results/forecasting/cryptic_tiered_validation.csv",
        "master": repo / "analysis/results/master_dataset.csv",
        "rig": repo / "analysis/results/rigorous/rigorous_metrics.json",
        "dock": repo / "analysis/results/rigorous/docking_controls.json",
    }
    missing = [str(p) for p in srcs.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("missing pipeline outputs required to build the bundle:\n  " + "\n  ".join(missing))

    who_stats = build_who(srcs["who"], out_dir / "who_catalogue.csv")
    cryptic_stats = build_cryptic(srcs["fdr"], srcs["tiered"], out_dir / "cryptic_evidence.csv")
    score_stats = build_scores(srcs["master"], out_dir / "mutation_scores.csv")
    model_card = build_model_card(srcs["rig"], srcs["dock"])
    (out_dir / "model_card.json").write_text(json.dumps(model_card, indent=2))

    provenance = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "generator": "tbrank build-bundle",
        "repo_commit": _git_commit(repo),
        "sources": {k: {"path": str(p.relative_to(repo)), "sha256": _sha256(p)} for k, p in srcs.items()},
        "bundle_files": {f: _sha256(out_dir / f) for f in EVIDENCE_FILES if f != "provenance.json"},
        "stats": {
            "who_catalogue": who_stats,
            "cryptic_evidence": cryptic_stats,
            "mutation_scores": score_stats,
            "headline_numbers": {
                "n_homoplasy_genomes": model_card["n_homoplasy_genomes"],
                "n_cryptic_isolates": model_card["claim_checks"]["overlap_check"]["n_cryptic_validation_isolates"],
                "oof_auroc": model_card["oof_performance"]["full_model"]["pooled_auroc"],
                "oof_auprc": model_card["oof_performance"]["full_model"]["pooled_auprc"],
                "matched_null_p": model_card["significance"]["matched_null"]["p_value"],
            },
            },
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
    return provenance
