#!/usr/bin/env python3
"""Generate the LaTeX tables for the TB Davidson manuscript from frozen CSVs.

Writes submission/manuscript/tables/*.tex. Every number is read from a
committed artifact; nothing is typed by hand.

Usage:
  python3 scripts/101_manuscript_tables.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "analysis" / "results"
OUT = BASE / "submission" / "manuscript" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
FOLDS = ["L1", "L2", "L3", "L4"]


def write(name: str, body: str) -> None:
    (OUT / name).write_text(body, encoding="utf-8")


def baselines() -> None:
    rows = []
    for drug, p in [("RIF", "tb_v1/rif_baselines/rif_baseline_fold_mean.csv"),
                    ("INH", "tb_v1/inh_baselines/inh_baseline_fold_mean.csv"),
                    ("MXF", "tb_v1/mxf_baselines/mxf_baseline_fold_mean.csv")]:
        d = pd.read_csv(RES / p).set_index("baseline")
        cells = [f"{d.loc[b, 'mean_auroc']:.3f}"
                 for b in ["B1_prevalence", "B2_lineage", "B3_catalogue",
                           "B4_recurrence", "B5_esm2", "B6_position",
                           "B7_combined"]]
        rows.append(f"{drug} & " + " & ".join(cells) + r" \\")
    write("tab_baselines.tex", "\n".join([
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Drug & B1 & B2 & B3 & B4 & B5 & B6 & B7 \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
    ]) + "\n")


def b7_folds() -> None:
    rows = []
    for drug in ["RIF", "INH", "MXF"]:
        m = pd.read_csv(RES / "tb_v1" / f"{drug.lower()}_baselines"
                        / f"{drug.lower()}_baseline_metrics.csv")
        b = m[m["baseline"].eq("B7_combined")].set_index("fold")
        cells = []
        for f in FOLDS:
            v = f"{b.loc[f, 'auroc']:.3f}"
            if "powered" in b.columns and not bool(b.loc[f, "powered"]):
                v += r"$^\dagger$"
            cells.append(v)
        rows.append(f"{drug} & " + " & ".join(cells) + r" \\")
    write("tab_b7_folds.tex", "\n".join([
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Drug & L1 & L2 & L3 & L4 \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
    ]) + "\n")


def power() -> None:
    rows = []
    for drug in ["RIF", "INH", "MXF"]:
        c = pd.read_parquet(BASE / "splits/tb_v1/s1_lineage_cohort.parquet",
                            columns=["s1_fold", f"{drug}_BINARY_PHENOTYPE",
                                     f"{drug}_PHENOTYPE_QUALITY"])
        c = c[c[f"{drug}_PHENOTYPE_QUALITY"].eq("HIGH")
              & c[f"{drug}_BINARY_PHENOTYPE"].isin(["R", "S"])
              & c["s1_fold"].isin(FOLDS)]
        for f in FOLDS:
            d = c[c["s1_fold"].eq(f)]
            nr = int((d[f"{drug}_BINARY_PHENOTYPE"] == "R").sum())
            ns = int((d[f"{drug}_BINARY_PHENOTYPE"] == "S").sum())
            flag = "yes" if nr >= 50 and ns >= 50 else r"no$^\dagger$"
            rows.append(f"{drug} & {f} & {nr} & {ns} & {flag} " + r"\\")
    write("tab_power.tex", "\n".join([
        r"\begin{tabular}{llrrl}",
        r"\toprule",
        r"Drug & Fold & R & S & Powered \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
    ]) + "\n")


def b5v() -> None:
    rows = []
    for drug in ["RIF", "INH", "MXF"]:
        if drug == "RIF":
            d = pd.read_csv(RES / "esm2_variant" / "b5v_eval.csv")
            b5 = d[d["baseline"].eq("B5_esm2")]["auroc"].mean()
            b5v = d[d["baseline"].eq("B5v_variant")]["auroc"].mean()
            u = pd.read_csv(RES / "esm2_variant" / "union_swap_metrics.csv")
            um = u.groupby("baseline")["auroc"].mean()
            b7o, b7v = um["B7_old"], um["B7v"]
        else:
            d = pd.read_csv(RES / "esm2_variant" / "multi_drug_b5v_metrics.csv")
            d = d[(d["drug"] == drug) & d["powered"]]
            b5 = d[d["baseline"].eq("B5_esm2")]["auroc"].mean()
            b5v = d[d["baseline"].eq("B5v_variant")]["auroc"].mean()
            b7o = d[d["baseline"].eq("B7_old")]["auroc"].mean()
            b7v = d[d["baseline"].eq("B7v")]["auroc"].mean()
        rows.append(f"{drug} & {b5:.3f} & {b5v:.3f} & {b7o:.3f} & {b7v:.3f} "
                    + r"\\")
    write("tab_b5v.tex", "\n".join([
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Drug & B5 & B5v & B7 & B7v \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
    ]) + "\n")


def censored() -> None:
    d = pd.read_csv(RES / "censored_stats" / "censored_stats.csv")
    rows = []
    for r in d.itertuples():
        rows.append(
            f"{r.drug} & {int(r.n):,} & {r.spearman_midpoint:.3f} & "
            f"{r.censored_cindex:.3f} & {r.beta:+.2f} "
            f"[{r.beta_ci_low:+.2f}, {r.beta_ci_high:+.2f}] & "
            f"{r.p_matched_C:.3f} " + r"\\")
    write("tab_censored.tex", "\n".join([
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Drug & $n$ & midpoint $\rho$ & censored $C$ & $\beta$ [95\% CI] & null $p$ \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
    ]) + "\n")


def transfer() -> None:
    d = pd.read_csv(RES / "transfer_checks" / "rif_to_rfb.csv")
    rows = []
    for r in d.itertuples():
        rows.append(f"{r.fold} & {int(r.n_R)}/{int(r.n_S)} & "
                    f"{r.auroc_transfer:.3f} & {r.auroc_native:.3f} & "
                    f"{r.delta_delta:+.3f} " + r"\\")
    write("tab_transfer.tex", "\n".join([
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Fold & RFB R/S & Transfer & Native & $\Delta$ \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
    ]) + "\n")


def s3() -> None:
    import json
    d = json.loads((RES / "transfer_checks" / "s3_gene_agnostic.json")
                   .read_text())
    write("tab_s3.tex", "\n".join([
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Item & Value \\",
        r"\midrule",
        f"Training variants & {d['train_n']} ({d['train_R']} R) " + r"\\",
        f"Held-out variants & {d['test_n']} ({d['test_R']} R) " + r"\\",
        "Held-out genes & " + ", ".join(d["test_genes"]) + r" \\",
        f"Held-out AUROC & {d['auroc_test']:.3f} " + r"\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]) + "\n")


def main() -> int:
    baselines(); b7_folds(); power(); b5v(); censored(); transfer(); s3()
    for p in sorted(OUT.glob("*.tex")):
        print(f"  {p.relative_to(BASE)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
