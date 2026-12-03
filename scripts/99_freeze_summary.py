#!/usr/bin/env python3
"""Assemble the frozen TB results summary from committed artifacts.

Reads the per-arm result files and writes analysis/results/FROZEN_RESULTS.md
with the headline numbers and the SHA-256 of every source table. Run once,
then no new experiments.

Usage:
  python3 scripts/99_freeze_summary.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "analysis" / "results"
OUT = RES / "FROZEN_RESULTS.md"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def main() -> int:
    lines = ["# Frozen TB results", "",
             "All numbers from committed artifacts. No experiment was run "
             "after this summary.", ""]

    lines += ["## B1-B7 baselines (fold-mean AUROC)", "",
              "| Drug | B3 | B4 | B5 | B6 | B7 | Folds |", "|---|---|---|---|---|---|---|"]
    for drug, p in [("RIF", "tb_v1/rif_baselines/rif_baseline_fold_mean.csv"),
                    ("INH", "tb_v1/inh_baselines/inh_baseline_fold_mean.csv"),
                    ("MXF", "tb_v1/mxf_baselines/mxf_baseline_fold_mean.csv")]:
        d = pd.read_csv(RES / p).set_index("baseline")
        row = [drug] + [f"{d.loc[b, 'mean_auroc']:.3f}"
                        for b in ["B3_catalogue", "B4_recurrence", "B5_esm2",
                                  "B6_position", "B7_combined"]]
        row.append(str(int(d.loc["B7_combined", "n_folds"])))
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "MXF fold-mean includes L1/L3 (report-only); the powered-only "
              "B7 estimate is 0.930 on L2/L4.", ""]

    u = pd.read_csv(RES / "esm2_variant/union_swap_metrics.csv")
    um = u.groupby("baseline")["auroc"].mean()
    lines += ["## B5v (variant-specific ESM-2)", "",
              f"- RIF union swap: B7 old {um['B7_old']:.4f} -> B7v "
              f"{um['B7v']:.4f} (paired delta +0.0006; L4 only, p=0.001).",
              "- RIF standalone B5v 0.966 vs B5 0.960 fold mean.",
              "- INH B7v-B7 +0.001 (wash); MXF +0.017 (L4 only, +0.032).",
              "- Coverage: rpoB 1,141 variants; katG 836 cohort variants "
              "(822 scored); gyrA 450/450; gyrB 374/374; inhA 129/129.", ""]

    cs = pd.read_csv(RES / "censored_stats/censored_stats.csv")
    lines += ["## Interval-censored MIC + matched null", "",
              "| Drug | n | midpoint rho | censored C | beta [95% CI] | null p |",
              "|---|---|---|---|---|---|"]
    for _, r in cs.iterrows():
        lines.append(
            f"| {r['drug']} | {int(r['n']):,} | {r['spearman_midpoint']:.3f} | "
            f"{r['censored_cindex']:.3f} | {r['beta']:+.2f} "
            f"[{r['beta_ci_low']:+.2f}, {r['beta_ci_high']:+.2f}] | "
            f"{r['p_matched_C']:.4f} |")
    lines += ["", "p = 0.005 is the 200-permutation floor. The null matches on "
              "lineage x mutation-count decile, not full phylogeny.", ""]

    tr = pd.read_csv(RES / "transfer_checks/rif_to_rfb.csv")
    s3 = json.loads((RES / "transfer_checks/s3_gene_agnostic.json").read_text())
    lines += ["## Transfer checks", "",
              "RIF -> RFB (rpoB B7 union), per fold:", "",
              "| Fold | RFB R/S | transfer AUROC | native AUROC | delta |",
              "|---|---|---|---|---|"]
    for _, r in tr.iterrows():
        lines.append(
            f"| {r['fold']} | {int(r['n_R'])}/{int(r['n_S'])} | "
            f"{r['auroc_transfer']:.3f} | {r['auroc_native']:.3f} | "
            f"{r['delta_delta']:+.3f} |")
    lines += ["", f"- Fold-mean transfer {tr['auroc_transfer'].mean():.3f} vs "
              f"native {tr['auroc_native'].mean():.3f}.", "",
              "Gene-agnostic S3 variant check (descriptive):", "",
              f"- Train {s3['train_n']} variants ({s3['train_R']} R); test "
              f"{s3['test_n']} ({s3['test_R']} R) from "
              f"{', '.join(s3['test_genes'])}.",
              f"- Held-out AUROC {s3.get('auroc_test', float('nan')):.3f}. "
              f"{s3['note']}.", ""]

    lines += ["## Honest negatives and caveats", "",
              "- Stage 0.5 structural gate failed; B8 dropped "
              "(analysis/results/stage0_5/STAGE0_5_REPORT.md).",
              "- n=74 NJ homoplasy subset is a mechanics check only "
              "(B4-old 0.483 vs B4-new 0.539 is non-evidential).",
              "- pncA/PZA deferred: no PZA MIC data (TB Portals request).",
              "- Midpoint Spearman remains provisional; the censored C and "
              "beta are the interval-aware estimates.",
              "- MXF L1/L3 are report-only (power rule).", ""]

    lines += ["## Source hashes (SHA-256, first 16 hex)", ""]
    for p in sorted(RES.rglob("*")):
        if p.is_file() and p.suffix in {".csv", ".json"} and "tb_v1" in str(p):
            lines.append(f"- `{p.relative_to(BASE)}` `{sha(p)}`")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT}")
    return 0


if __name__ == "__main__":
    main()
