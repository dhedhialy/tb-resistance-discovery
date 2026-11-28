#!/usr/bin/env python3
"""Render the INH and MXF B1-B7 baseline reports from harness outputs.

Reads only the frozen artifacts written by scripts/52_inh_mxf_baselines.py and
the frozen cohort, and writes INH_BASELINES.md / MXF_BASELINES.md next to them.

Usage:
  python3 scripts/53_inh_mxf_report.py --drug both
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = Path(__file__).resolve().parents[1]
OUT_ROOT = BASE / "analysis" / "results" / "tb_v1"
SPLITS = BASE / "splits" / "tb_v1"
FOLDS = ["L1", "L2", "L3", "L4"]
DRUGS = {
    "INH": {"prefix": "inh", "genes": "katG, inhA"},
    "MXF": {"prefix": "mxf", "genes": "gyrA, gyrB"},
}
ORDER = [
    "B1_prevalence", "B2_lineage", "B3_catalogue", "B4_recurrence",
    "B5_esm2", "B6_position", "B7_combined",
]
LABELS = {
    "B1_prevalence": "B1 prevalence",
    "B2_lineage": "B2 lineage",
    "B3_catalogue": "B3 catalogue",
    "B4_recurrence": "B4 recurrence",
    "B5_esm2": "B5 ESM-2",
    "B6_position": "B6 position",
    "B7_combined": "B7 combined",
}


def f3(x) -> str:
    return "—" if pd.isna(x) else f"{x:.3f}"


def f2(x) -> str:
    return "—" if pd.isna(x) else f"{x:.2f}"


def fs(x) -> str:
    return "—" if pd.isna(x) else f"{x:+.3f}"


def git_commit(path: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", path],
            cwd=BASE, text=True,
        ).strip()
    except Exception:
        return "unknown"


def load_drug(drug: str, root: Path = OUT_ROOT) -> dict:
    cfg = DRUGS[drug]
    out = root / f"{cfg['prefix']}_baselines"
    manifest = json.loads((out / "run_manifest.json").read_text())
    metrics = pd.read_csv(out / f"{cfg['prefix']}_baseline_metrics.csv")
    pooled = pd.read_csv(out / f"{cfg['prefix']}_baseline_pooled.csv")
    fold_mean = pd.read_csv(out / f"{cfg['prefix']}_baseline_fold_mean.csv")
    deltas = pd.read_csv(out / f"{cfg['prefix']}_baseline_deltas.csv")
    perm = json.loads(
        (out / f"{cfg['prefix']}_baseline_permutation.json").read_text()
    )
    pred = pd.read_parquet(out / f"{cfg['prefix']}_baseline_predictions.parquet")
    return {
        "out": out, "manifest": manifest, "metrics": metrics,
        "pooled": pooled, "fold_mean": fold_mean, "deltas": deltas,
        "perm": perm, "pred": pred,
    }


def powered_pooled(pred: pd.DataFrame, powered_folds: list[str]) -> pd.DataFrame:
    rows = []
    sub = pred[pred["s1_fold"].isin(powered_folds)]
    for b in ORDER:
        d = sub[(sub["baseline"] == b) & np.isfinite(sub["score"])]
        if d.empty:
            continue
        y, s = d["y"].values, d["score"].values
        mic = d["mic_log2"].values
        rho = (
            spearmanr(s, mic).correlation
            if np.std(s) > 1e-12 and np.isfinite(mic).sum() >= 10
            else np.nan
        )
        rows.append({
            "baseline": b, "n": len(d),
            "auroc": roc_auc_score(y, s),
            "auprc": average_precision_score(y, s),
            "spearman": rho,
        })
    return pd.DataFrame(rows)


def censoring_count(drug: str) -> tuple[int, int]:
    c = pd.read_parquet(
        SPLITS / "s1_lineage_cohort.parquet",
        columns=[
            "UNIQUEID", "s1_fold", f"{drug}_PHENOTYPE_QUALITY",
            f"{drug}_BINARY_PHENOTYPE", f"{drug}_mic_censored",
        ],
    )
    c = c[
        c[f"{drug}_PHENOTYPE_QUALITY"].eq("HIGH")
        & c[f"{drug}_BINARY_PHENOTYPE"].isin(["R", "S"])
        & c["s1_fold"].isin(FOLDS)
    ]
    return int(c[f"{drug}_mic_censored"].sum()), int(len(c))


def render(drug: str, data: dict) -> str:
    cfg = DRUGS[drug]
    m = data["manifest"]
    metrics = data["metrics"]
    pooled = data["pooled"]
    deltas = data["deltas"]
    perm = data["perm"]
    powered_folds = [
        f for f in FOLDS if m["fold_power"][f]["powered"]
    ]
    report_only = [f for f in FOLDS if f not in powered_folds]
    b4_undef = set(m.get("b4_undefined_folds", []))
    defined_folds = [f for f in FOLDS if f not in b4_undef]
    n_cens, n_tot = censoring_count(drug)
    features = m["features"]
    cohort = m["cohort"]

    lines: list[str] = []
    add = lines.append

    add(f"# {drug} B1–B7 baseline report")
    add("")
    add(f"**Frozen protocol:** `PRE_REGISTRATION.md` (SHA-256 "
        f"`{m['inputs']['PRE_REGISTRATION.md']}`)  ")
    amend = BASE / "INH_MXF_AMENDMENT.md"
    amend_hash = (
        hashlib.sha256(amend.read_bytes()).hexdigest()
        if amend.exists() else "missing"
    )
    add(f"**Extension amendment:** `INH_MXF_AMENDMENT.md` (SHA-256 "
        f"`{amend_hash}`)  ")
    add(f"**Frozen splits:** `splits/tb_v1/` at commit "
        f"`{git_commit('splits/tb_v1')}`  ")
    add(f"**Harness:** `{m['script']}` (SHA-256 `{m['script_sha256']}`)  ")
    self_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    add(f"**Report generator:** `scripts/53_inh_mxf_report.py` (SHA-256 "
        f"`{self_hash}`)  ")
    add(f"**Created:** {m['created_utc']}")
    add("")
    add(f"This report covers **Arm A, {drug} only**, genes **{cfg['genes']}**, "
        "under the S1 leave-one-major-lineage-out folds. No structural (B8) "
        "feature has been fitted. All numbers are HIGH-quality "
        f"{drug} phenotypes, `R/S` only.")
    add("")
    add("---")
    add("")

    add("## 1. Exact columns used")
    add("")
    add("| Source | Columns |")
    add("|---|---|")
    add(f"| `splits/tb_v1/s1_lineage_cohort.parquet` | "
        f"`{drug}_BINARY_PHENOTYPE`, `{drug}_MIC`, "
        f"`{drug}_PHENOTYPE_QUALITY`, `{drug}_log2_mid`, "
        f"`{drug}_mic_censored`, `s1_fold`, `subject_id`, `sublineage` |")
    add("| `splits/tb_v1/s3_s4_cohort_mutations.parquet` | "
        "`UNIQUEID`, `GENE`, `MUTATION`, `POSITION`, `residue_pos`, "
        "`is_coding`, `is_promoter`, `model_eligible` |")
    add("| `data/who/who_2021_mutations.csv` | `gene`, `mutation`, "
        "`residue_pos`, `pred`, `drug` |")
    add("| `analysis/results/hotspot_model/residue_hotspot_data.csv` | "
        "`gene`, `residue_pos`, `esm2_intolerance` |")
    add("")
    add(f"The label is `{drug}_BINARY_PHENOTYPE ∈ {{R,S}}`; the co-primary "
        f"MIC target is `{drug}_log2_mid`. {n_cens}/{n_tot} isolates "
        "have interval-censored MIC (`<=`/`>`); the midpoint ρ is provisional.")
    add("")
    add("---")
    add("")

    add("## 2. Cohort and features")
    add("")
    add("| Item | Value |")
    add("|---|---:|")
    add(f"| Isolates (HIGH {drug}, S1 folds) | {cohort['n']:,} |")
    add(f"| Subjects | {cohort['n_subjects']:,} |")
    add(f"| R / S | {cohort['n_R']:,} / {cohort['n_S']:,} |")
    add(f"| Variants after lineage-marker exclusion | "
        f"{features['variants']:,} |")
    add(f"| Feature positions (gene × residue/promoter) | "
        f"{features['positions']:,} |")
    add(f"| WHO-2021 {drug} R catalogue entries | "
        f"{features['who_2021_R']} |")
    add(f"| Catalogue entries observed in cohort | "
        f"{features['who_observed_in_cohort']} |")
    add(f"| Positions with ESM-2 score | "
        f"{features['esm2_positions_with_score']:,} |")
    add(f"| Promoter positions | {features['promoter_positions']} |")
    add(f"| Lineage-marker rows excluded | "
        f"{features['lineage_marker_rows_excluded']:,} |")
    add("")
    if drug == "INH":
        add("> The frozen WHO-2021 INH R list contains only `katG` S315N, "
            "S315T, and W328L; it has no `inhA` promoter R entry. B3 is "
            "therefore a deliberately conservative catalogue baseline, not "
            "the full clinical INH catalogue.")
        add("")

    add("Per-fold test sizes, prevalence, and power:")
    add("")
    add("| Fold | n | R | S | prevalence | powered | B4 |")
    add("|---|---:|---:|---:|---:|---|---|")
    for fold in FOLDS:
        fp = m["fold_power"][fold]
        n = fp["n_R"] + fp["n_S"]
        b4 = "undefined" if fold in b4_undef else "defined"
        add(f"| {fold} | {n:,} | {fp['n_R']:,} | {fp['n_S']:,} | "
            f"{fp['n_R']/n:.3f} | {'yes' if fp['powered'] else 'no †'} | "
            f"{b4} |")
    add("")
    if report_only:
        add(f"† Report-only: {', '.join(report_only)} fail the pre-registered "
            "power rule (≥50 R and ≥50 S). They are shown but excluded from "
            "the powered-fold summaries and from any claim.")
        add("")

    # AUROC
    add("## 3. AUROC by fold (primary metric)")
    add("")
    header = "| Baseline | " + " | ".join(
        f + ("†" if f in report_only else "") for f in FOLDS
    ) + " |"
    add(header)
    add("|---|" + "---|" * len(FOLDS))
    piv = metrics.pivot(index="baseline", columns="fold", values="auroc")
    for b in ORDER:
        cells = []
        for fold in FOLDS:
            v = piv.loc[b, fold] if b in piv.index else np.nan
            if b == "B4_recurrence" and fold in b4_undef:
                cells.append("undef")
            else:
                cells.append(f3(v))
        add(f"| {LABELS[b]} | " + " | ".join(cells) + " |")
    add("")

    add("**Strongest baseline per fold (selected on test AUROC for description "
        "only; the final gate must select on training CV, not test):**")
    add("")
    add("| Fold | Best baseline | AUROC |")
    add("|---|---|---|")
    for fold in FOLDS:
        sub = metrics[(metrics["fold"] == fold) & np.isfinite(metrics["auroc"])]
        sub = sub[~((sub["baseline"] == "B4_recurrence") & (fold in b4_undef))]
        if sub.empty:
            add(f"| {fold} | — | — |")
            continue
        best = sub.loc[sub["auroc"].idxmax()]
        suffix = " †" if fold in report_only else ""
        add(f"| {fold}{suffix} | {LABELS[best['baseline']]} | "
            f"{best['auroc']:.3f} |")
    add("")

    # AUPRC
    add("## 4. AUPRC by fold (secondary; prevalence differs by fold)")
    add("")
    add(header)
    add("|---|" + "---|" * len(FOLDS))
    piv = metrics.pivot(index="baseline", columns="fold", values="auprc")
    for b in ORDER:
        cells = []
        for fold in FOLDS:
            v = piv.loc[b, fold] if b in piv.index else np.nan
            if b == "B4_recurrence" and fold in b4_undef:
                cells.append("undef")
            else:
                cells.append(f3(v))
        add(f"| {LABELS[b]} | " + " | ".join(cells) + " |")
    prev = metrics.drop_duplicates("fold").set_index("fold")["prevalence_R"]
    add("| prevalence | " + " | ".join(f3(prev.get(f)) for f in FOLDS) + " |")
    add("")

    # Spearman
    add("## 5. Spearman ρ with log2 MIC midpoint (co-primary, provisional)")
    add("")
    add(header)
    add("|---|" + "---|" * len(FOLDS))
    piv = metrics.pivot(index="baseline", columns="fold",
                        values="spearman_log2mic")
    for b in ORDER:
        cells = []
        for fold in FOLDS:
            v = piv.loc[b, fold] if b in piv.index else np.nan
            if b == "B4_recurrence" and fold in b4_undef:
                cells.append("undef")
            else:
                cells.append(f3(v))
        add(f"| {LABELS[b]} | " + " | ".join(cells) + " |")
    add("")
    add("B1/B2 are constant within a fold, so ρ is undefined. The midpoint ρ "
        "is not interval-aware; the final co-primary analysis needs an "
        "interval-censored method.")
    add("")

    # Fold mean
    add("## 6. Fold-mean summary")
    add("")
    add("Means below use **powered folds only** and skip undefined B4.")
    add("")
    add("| Baseline | mean AUROC | mean AUPRC | mean ρ | min AUROC | "
        "max AUROC | folds |")
    add("|---|---|---|---|---|---|---:|")
    for b in ORDER:
        d = metrics[
            (metrics["baseline"] == b)
            & metrics["powered"]
            & np.isfinite(metrics["auroc"])
        ]
        if d.empty:
            add(f"| {LABELS[b]} | — | — | — | — | — | 0 |")
            continue
        add(f"| {LABELS[b]} | {d['auroc'].mean():.3f} | "
            f"{d['auprc'].mean():.3f} | "
            f"{f3(d['spearman_log2mic'].mean())} | "
            f"{d['auroc'].min():.3f} | {d['auroc'].max():.3f} | "
            f"{len(d)} |")
    add("")

    # Pooled
    add("## 7. Pooled out-of-fold (secondary)")
    add("")
    add("All test rows concatenated (B4 covers only its defined folds; see the "
        "note below). Pooled AUROC mixes fold prevalences and is not the "
        "primary estimand.")
    add("")
    add("| Baseline | n | AUROC | CI low | CI high | AUPRC | ρ |")
    add("|---|---:|---|---|---|---|---|")
    for b in ORDER:
        r = pooled[pooled["baseline"] == b]
        if r.empty:
            continue
        r = r.iloc[0]
        add(f"| {LABELS[b]} | {int(r['n']):,} | {f3(r['auroc'])} | "
            f"{f3(r['auroc_ci_low'])} | {f3(r['auroc_ci_high'])} | "
            f"{f3(r['auprc'])} | {f3(r['spearman_log2mic'])} |")
    add("")
    if report_only:
        pp = powered_pooled(data["pred"], powered_folds)
        add(f"**Powered-folds-only pooled sensitivity** "
            f"({', '.join(powered_folds)}):")
        add("")
        add("| Baseline | n | AUROC | AUPRC | ρ |")
        add("|---|---:|---|---|---|")
        for b in ORDER:
            r = pp[pp["baseline"] == b]
            if r.empty:
                continue
            r = r.iloc[0]
            add(f"| {LABELS[b]} | {int(r['n']):,} | {f3(r['auroc'])} | "
                f"{f3(r['auprc'])} | {f3(r['spearman'])} |")
        add("")
    if b4_undef:
        add(f"> In the all-fold pooled table, B4 covers "
            f"{', '.join(defined_folds)}; in the powered-only table it covers "
            f"{', '.join([f for f in powered_folds if f not in b4_undef])}. "
            f"It is undefined on {', '.join(sorted(b4_undef))} and is not "
            "comparable to B7 on all rows.")
        add("")
    add("> **Pooling warning.** B1/B2 are constant within each fold (AUROC "
        "0.5), but their pooled AUROC can depart from 0.5 when fold "
        "prevalences differ. That is Simpson's paradox, not skill.")
    add("")

    # Deltas
    add("## 8. Paired cluster bootstrap: B7 minus each baseline")
    add("")
    add("Positive Δ means B7 is better. `p(Δ≤0)` is the one-sided paired "
        f"bootstrap probability; {m['n_boot']:,} subject-cluster resamples. "
        "Undefined-B4 folds are omitted.")
    add("")
    add("| Fold | Baseline | Δ AUROC | CI low | CI high | p(Δ≤0) |")
    add("|---|---|---|---|---|---|")
    for fold in FOLDS + ["pooled"]:
        d = deltas[deltas["fold"] == fold]
        if d.empty:
            continue
        suffix = " †" if fold in report_only else ""
        for b in ORDER:
            if b == "B7_combined":
                continue
            r = d[d["baseline"] == b]
            if r.empty:
                continue
            r = r.iloc[0]
            add(f"| {fold}{suffix} | {LABELS[b]} | {fs(r['delta'])} | "
                f"{fs(r['ci_low'])} | {fs(r['ci_high'])} | "
                f"{r['p_delta_le_0']:.4f} |")
    add("")
    if b4_undef:
        add(f"Pooled B4 comparisons use only {', '.join(defined_folds)}; the "
            f"other folds are excluded because B4 is undefined there.")
        add("")

    # Permutation
    add("## 9. Unmatched permutation null for B7")
    add("")
    add(f"Training labels permuted, test labels fixed, {m['n_perm']} "
        "permutations per fold.")
    add("")
    add("| Fold | Observed AUROC | Null mean | Null q95 | p | n perm |")
    add("|---|---|---|---|---|---:|")
    for fold in FOLDS:
        if fold not in perm:
            continue
        r = perm[fold]
        suffix = " †" if fold in report_only else ""
        add(f"| {fold}{suffix} | {r['observed_auroc']:.3f} | "
            f"{r['null_mean']:.3f} | {r['null_q95']:.3f} | "
            f"{r['p_unmatched']:.4f} | {r['n_perm']} |")
    add("")
    add("This is a sanity check only. The pre-registered "
        "`gene × lineage × homoplasy-decile` matched null is reserved for the "
        "B8 gate; no B8 is fitted here.")
    add("")

    # Interpretation
    add("## 10. What this means")
    add("")

    def fold_mean_metric(b: str, folds: list[str], col: str) -> float:
        d = metrics[
            (metrics["baseline"] == b)
            & metrics["fold"].isin(folds)
            & np.isfinite(metrics[col])
        ]
        return float(d[col].mean()) if len(d) else float("nan")

    covered = [
        b for b in ORDER
        if b != "B7_combined"
        and not (b == "B4_recurrence" and b4_undef)
    ]
    b7 = fold_mean_metric("B7_combined", powered_folds, "auroc")
    single_b = max(
        covered, key=lambda b: fold_mean_metric(b, powered_folds, "auroc")
    )
    single = fold_mean_metric(single_b, powered_folds, "auroc")
    b3 = fold_mean_metric("B3_catalogue", powered_folds, "auroc")
    b4_folds = [f for f in powered_folds if f not in b4_undef]
    b4 = fold_mean_metric("B4_recurrence", b4_folds, "auroc")
    b5 = fold_mean_metric("B5_esm2", powered_folds, "auroc")
    margin = b7 - single
    tie = ", a tie at this precision" if abs(margin) < 0.005 else ""
    add(f"1. **B7 powered-fold mean AUROC is {b7:.3f}.** The strongest "
        f"fully-covered single-source baseline is {LABELS[single_b]} at "
        f"{single:.3f} (Δ = {margin:+.3f}{tie}); B3 (catalogue carrier) is "
        f"{b3:.3f}.")
    add(f"2. **B4 availability and performance differ by drug.** "
        f"Powered-fold means are B4 {f3(b4)} on {', '.join(b4_folds)} and B5 "
        f"{f3(b5)} on {', '.join(powered_folds)}. B4 is undefined on "
        f"{', '.join(sorted(b4_undef)) if b4_undef else 'no folds'} because "
        "the training folds have fewer than two assigned sublineages, so its "
        "mean is not directly comparable to B7's on the full powered set.")
    b7d = deltas[
        (deltas["baseline"] == "B3_catalogue")
        & (deltas["fold"].isin(powered_folds))
    ]
    n_beat_b3 = int((b7d["ci_low"] > 0).sum())
    add(f"3. **B7 beats B3 with a CI excluding zero on {n_beat_b3}/"
        f"{len(powered_folds)} powered folds.** The catalogue rule is the "
        "clinical baseline the model must improve on.")
    b4_d = deltas[
        (deltas["baseline"] == "B4_recurrence")
        & (deltas["fold"].isin(b4_folds))
    ]
    if len(b4_d):
        if len(b4_folds) == 1:
            spread = f"only {b4_folds[0]} is available"
        else:
            spread = (f"range {b4_d['delta'].min():+.3f} to "
                      f"{b4_d['delta'].max():+.3f}")
        add(f"4. **B7 adds little over B4 where B4 exists.** Mean paired "
            f"Δ(B7−B4) = {b4_d['delta'].mean():+.3f} across "
            f"{', '.join(b4_folds)} ({spread}). The union's gains are mainly "
            "over B3 and B6, not over the strongest single-source feature.")
    b7_rho = fold_mean_metric("B7_combined", powered_folds, "spearman_log2mic")
    rho_candidates = [
        b for b in covered
        if pd.notna(fold_mean_metric(b, powered_folds, "spearman_log2mic"))
    ]
    best_rho_b = max(
        rho_candidates,
        key=lambda b: fold_mean_metric(b, powered_folds, "spearman_log2mic"),
    ) if rho_candidates else None
    best_rho = (
        fold_mean_metric(best_rho_b, powered_folds, "spearman_log2mic")
        if best_rho_b else float("nan")
    )
    if pd.notna(b7_rho) and pd.notna(best_rho):
        drho = b7_rho - best_rho
        rel = "above" if drho > 0 else "below"
        tie_rho = " (essentially tied)" if abs(drho) < 0.01 else ""
        low = []
        for fold in powered_folds:
            r = metrics[
                (metrics["baseline"] == "B7_combined")
                & (metrics["fold"] == fold)
            ]
            if r.empty:
                continue
            r = r.iloc[0]
            if (pd.notna(r["spearman_log2mic"])
                    and r["spearman_log2mic"] < 0.30
                    and r["auroc"] > 0.85):
                low.append(
                    f"{fold} (ρ={r['spearman_log2mic']:.3f}, "
                    f"AUROC={r['auroc']:.3f})"
                )
        extra = ""
        if low:
            extra = (" On " + ", ".join(low) + ", B7's AUROC is high but its "
                     "ρ is low; the classifier and the MIC ranker disagree "
                     "there.")
        add(f"5. **B7 mean ρ is {b7_rho:.3f}, {rel} the best fully-covered "
            f"single-source mean ρ of {best_rho:.3f} "
            f"({LABELS.get(best_rho_b, best_rho_b)}); Δ = {drho:+.3f}"
            f"{tie_rho}.** AUROC and ρ are co-primary and need not agree; an "
            "AUROC gain that lowers ρ is not a free win." + extra)
    if report_only:
        add(f"6. **Only {', '.join(powered_folds)} are powered.** "
            f"{', '.join(report_only)} are report-only and must not be used "
            "to claim superiority; their CIs are wide and their prevalence is "
            "extreme.")
    else:
        add("6. **All four folds are powered**, so every fold contributes to "
            "the primary comparison.")
    add(f"7. **The permutation floor is p = {1/(m['n_perm']+1):.4f}.** "
        "The unmatched null is a sanity check, not the B8 gate.")
    add("")

    # Caveats
    add("## 11. Caveats and what is deliberately not claimed")
    add("")
    add("- **Lineage-marker exclusion.** `gyrA` E21Q, `gyrA` G668D, "
        "`gyrA` S95T, and `katG` R463L are near-universal lineage markers. "
        "They are removed from B4/B5/B6 because max-over-positions would "
        "otherwise collapse to a gene-level \"any mutation\" feature, which "
        "`PRE_REGISTRATION.md` bans. They remain in the raw table and are not "
        "features. **This exclusion was introduced after a smoke test and "
        "before the full run; it is a post-hoc design choice, disclosed in the "
        "amendment.**")
    add("- **Promoter variants.** Coding variants use the amino-acid residue; "
        "promoter/intergenic eligible variants use the nucleotide `POSITION`. "
        "The gene is part of every key. Promoter positions enter B4/B6 only: "
        "there are no WHO-2021 promoter R entries for these drugs, and B5 has "
        "no residue to score.")
    add("- **B4 is a coarse proxy.** It counts distinct training sublineages "
        "per position. It is undefined when the training folds contain fewer "
        "than two assigned sublineages (here: "
        f"{', '.join(sorted(b4_undef)) if b4_undef else 'none'}). In those "
        "folds B7 omits B4 rather than substituting an any-mutation feature. "
        "Because `SUBLINEAGE_NAME` is populated almost entirely in L4, B4 for "
        "the L1–L3 held-out folds is estimated from the L4 training "
        "sublineages; it is not a balanced pan-lineage homoplasy estimate.")
    add("- **B5 is per-residue ESM-2 intolerance**, not a mutation-specific "
        "embedding or a zero-shot variant-effect score. B4 and B5 are "
        "correlated by construction: both are max-over-carried-positions, and "
        "positions that recur across sublineages tend to be ESM-2-intolerant. "
        "Their similar fold means are not two independent signals.")
    add(f"- **Interval censoring.** {n_cens}/{n_tot} MICs are censored; ρ uses "
        "the log2 midpoint and is provisional.")
    add("- **No B8.** Stage 0.5 failed its frozen gate "
        "(`analysis/results/stage0_5/STAGE0_5_REPORT.md`), so no structural, "
        "pocket, or stability feature enters any model here.")
    add("- **No temporal claim.** S1 is lineage-held-out, not temporal.")
    add("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drug", choices=["INH", "MXF", "both"], default="both")
    ap.add_argument("--results-root", type=Path, default=OUT_ROOT)
    args = ap.parse_args()
    drugs = ["INH", "MXF"] if args.drug == "both" else [args.drug]
    for drug in drugs:
        data = load_drug(drug, args.results_root)
        text = render(drug, data)
        path = data["out"] / f"{drug}_BASELINES.md"
        path.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
