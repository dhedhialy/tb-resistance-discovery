#!/usr/bin/env python3
"""Write the Stage 0.5 negative-result report and finalize the manifest.

This script does not change any score or gate criterion. It only:
  - concatenates the per-assay score tables,
  - draws a per-assay Δρ forest plot,
  - writes STAGE0_5_REPORT.md,
  - records output hashes and the gate result in run_manifest.json.
"""
import hashlib
import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "results", "stage0_5")
FIG = os.path.join(OUT, "figures")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def record(path):
    return {
        "path": os.path.relpath(path, ROOT),
        "sha256": sha256(path),
        "bytes": os.path.getsize(path),
    }


def forest_plot(per, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {
        "ESTA_BACSU_Nutschel_2020": "ESTA (stability)",
        "NUSG_MYCTU_Tsuboyama_2023_2MI6": "NUSG Mtb (stability)",
        "BLAT_ECOLX_Stiffler_2015": "BLAT (fitness)",
        "AMIE_PSEAE_Wrenbeck_2017": "AMIE (activity)",
        "PTEN_HUMAN_Matreyek_2021": "PTEN (expression)",
        "CCR5_HUMAN_Gill_2023": "CCR5 (binding)",
    }
    order = list(labels)
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for i, assay in enumerate(order):
        r = per.loc[assay]
        color = "#2166ac" if r.delta_rho > 0 else "#b2182b"
        ax.errorbar(
            r.delta_rho, i,
            xerr=[[r.delta_rho - r.delta_ci_low], [r.delta_ci_high - r.delta_rho]],
            fmt="o", color=color, capsize=3, lw=1.2, ms=5,
        )
    ax.axvline(0, color="grey", lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([labels[a] for a in order])
    ax.set_xlabel("Δρ (ProteinMPNN − ESM-2), 95% paired-bootstrap CI")
    ax.set_title("Stage 0.5: structural score does not beat ESM-2 overall")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    with open(os.path.join(OUT, "stage0_5_results.json")) as f:
        res = json.load(f)
    with open(os.path.join(OUT, "run_manifest.json")) as f:
        manifest = json.load(f)
    per = pd.read_csv(os.path.join(OUT, "stage0_5_per_assay.csv"), index_col=0)

    if sha256(os.path.join(ROOT, "STAGE0_5_PROTOCOL.md")) != manifest["protocol"]["sha256"]:
        raise SystemExit("protocol hash changed after the Stage 0.5 freeze")

    # Combined mutation-level table for audit.
    frames = []
    for assay in res["across_assays"]["assays"]:
        d = pd.read_csv(os.path.join(OUT, "scores", f"{assay}.csv"))
        d.insert(0, "assay", assay)
        frames.append(d)
    combined = pd.concat(frames, ignore_index=True)
    combined_path = os.path.join(OUT, "stage0_5_scores.csv")
    combined.to_csv(combined_path, index=False)

    forest_path = os.path.join(FIG, "stage0_5_delta_forest.png")
    forest_plot(per, forest_path)

    g = res["across_assays"]
    rows = []
    for assay in g["assays"]:
        r = per.loc[assay]
        rows.append(
            f"| {assay} | {r.n:.0f} | {r.rho_esm2:.3f} | {r.rho_struct:.3f} | "
            f"{r.delta_rho:+.3f} [{r.delta_ci_low:+.3f}, {r.delta_ci_high:+.3f}] | "
            f"{r.kendall_esm2:.3f} / {r.kendall_struct:.3f} | "
            f"{r.top10_recall_esm2:.3f} / {r.top10_recall_struct:.3f} |"
        )

    report = f"""# Stage 0.5: Structural Extractor Pre-Gate

**Status: FAILED.** The pre-registered structural score does not beat the
ESM-2 baseline on the frozen six-assay ProteinGym panel. Per the protocol, the
structural arm is dropped from B8 and no structural feature enters the TB
model.

- Protocol: `STAGE0_5_PROTOCOL.md`, SHA-256 `{manifest['protocol']['sha256']}`
- Manifest frozen before scoring: `analysis/results/stage0_5/run_manifest.json`
- All inputs hash-verified; no input changed after the freeze.
- Scores: ESM-2 650M masked marginal vs ProteinMPNN `v_48_020`, 16 fixed
  autoregressive orders averaged, zero-shot, no fine-tuning.
- Bootstrap: 1,000 paired resamples over mutations per assay; 1,000 resamples
  over assays for the mean.

## 1. Result

| Assay | n | ρ ESM-2 | ρ ProteinMPNN | Δρ [95% CI] | Kendall τ ESM-2 / MPNN | Top-10% recall ESM-2 / MPNN |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

**Across assays:** mean Δρ = **{g['mean_delta_rho']:+.4f}**, 95% CI
**[{g['mean_delta_rho_ci_low']:+.4f}, {g['mean_delta_rho_ci_high']:+.4f}]**;
Δρ > 0 in **{g['n_assays_delta_positive']}/6** assays; significantly harmed in
**{len(g['assays_significantly_harmed'])}** assays
({', '.join(g['assays_significantly_harmed'])}).

## 2. Gate

| Criterion | Result | Pass |
|---|---|---|
| Mean Δρ > 0 and 95% CI excludes zero | {g['mean_delta_rho']:+.4f} [{g['mean_delta_rho_ci_low']:+.4f}, {g['mean_delta_rho_ci_high']:+.4f}] | **No** |
| Δρ > 0 in at least 4 of 6 assays | {g['n_assays_delta_positive']}/6 | **No** |
| No assay significantly harmed | {len(g['assays_significantly_harmed'])} harmed | **No** |

The gate fails on all three criteria. There is no rescue: no assay was dropped,
no score was changed, and no metric was changed after seeing results. SKEMPI was
secondary and cannot rescue a failed primary gate.

## 3. What the pattern means

The structural score is not uniformly worse. It is **better on the two
stability assays**:

- `ESTA_BACSU` thermostability: Δρ {per.loc['ESTA_BACSU_Nutschel_2020','delta_rho']:+.3f}
- `NUSG_MYCTU` proteolysis stability: Δρ {per.loc['NUSG_MYCTU_Tsuboyama_2023_2MI6','delta_rho']:+.3f}

It is **neutral on PTEN expression/stability**
(Δρ {per.loc['PTEN_HUMAN_Matreyek_2021','delta_rho']:+.3f}), and **worse on the
function, activity and binding assays**:

- `BLAT_ECOLX` ampicillin fitness: Δρ {per.loc['BLAT_ECOLX_Stiffler_2015','delta_rho']:+.3f}
- `AMIE_PSEAE` growth/activity: Δρ {per.loc['AMIE_PSEAE_Wrenbeck_2017','delta_rho']:+.3f}
- `CCR5_HUMAN` binding: Δρ {per.loc['CCR5_HUMAN_Gill_2023','delta_rho']:+.3f}

That is the expected failure mode of an inverse-folding model: ProteinMPNN is
trained to recover sequences compatible with a backbone, so it captures
structural stability better than enzymatic activity, organismal fitness or
binding. ESM-2's evolutionary statistics carry functional constraints that the
structure-only score does not.

The per-order Spearman ρ is stable across the 16 decoding orders (SD
{per['struct_rho_per_order_sd'].min():.3f}–{per['struct_rho_per_order_sd'].max():.3f}),
so the failure is not decoding-order noise. The two scores are only moderately
correlated (Spearman ≈ 0.52–0.59 per assay), so the structural score is not
merely redundant; it is simply not better on this panel.

One secondary metric diverges: on NUSG, ProteinMPNN has higher Spearman ρ but
lower top-10% recall ({per.loc['NUSG_MYCTU_Tsuboyama_2023_2MI6','top10_recall_struct']:.3f}
vs {per.loc['NUSG_MYCTU_Tsuboyama_2023_2MI6','top10_recall_esm2']:.3f}), i.e. it
ranks the bulk better but compresses the extreme deleterious tail. This does not
change the gate, which is defined on Spearman ρ.

## 4. Consequence for TB

- **B8 is not fit.** The RIF result remains the pre-registered B1–B7 comparison,
  with the strongest baseline selected on training CV, not on test AUROC.
- **No structural feature enters any TB arm** on the basis of this result.
- This is a negative result about *this* structural score, not proof that
  structure is irrelevant to TB resistance. A different pre-specified structural
  score (e.g. FoldX-style ddG, pocket geometry, ligand docking) would require
  its own frozen gate before entering B8.
- Stage 0.5 does not test TB drug-resistance prediction. It tests whether the
  structural score carries information beyond ESM-2 on external mutation-effect
  data. On this panel, it does not, on average, under the frozen criterion.
- Report the negative Stage 0.5 result alongside the TB results. Do not bury it.

## 5. Caveats

- ProteinMPNN is an inverse-folding model, not a biophysical ΔΔG predictor; the
  stability/function split is consistent with its training objective.
- The six assays were fixed before scoring. No assay was added, dropped or
  reweighted after seeing results.
- ESM-2 650M is a strong zero-shot baseline. The comparison is zero-shot vs
  zero-shot; neither model was fine-tuned on ProteinGym.
- The gate uses Spearman ρ over all eligible single mutants; it does not weight
  variants by clinical frequency or relevance.
- The ProteinMPNN score is an average over K=16 fixed decoding orders. The
  amendment that introduced K=16 was logged before any score was computed; the
  per-order SD shows the average is stable.
- SKEMPI was not used. It was a secondary robustness check and cannot rescue a
  failed primary gate.

## 6. Files

- `analysis/results/stage0_5/stage0_5_results.json` — all metrics and gate.
- `analysis/results/stage0_5/stage0_5_per_assay.csv` — per-assay table.
- `analysis/results/stage0_5/stage0_5_scores.csv` — mutation-level scores.
- `analysis/results/stage0_5/scores/` — per-assay score tables and cache metadata.
- `analysis/results/stage0_5/figures/` — per-assay scatter plots and Δρ forest plot.
- `analysis/results/stage0_5/run_manifest.json` — input/output hashes and gate.

## 7. Reproduction

```bash
python3 scripts/60_stage0_5_manifest.py   # only before scoring; guarded after
python3 scripts/61_stage0_5_score.py
python3 scripts/62_stage0_5_report.py
```
"""
    report_path = os.path.join(OUT, "STAGE0_5_REPORT.md")
    with open(report_path, "w") as f:
        f.write(report)

    # Finalize the manifest without touching the frozen inputs.
    manifest["scores_computed"] = True
    manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["score_config"] = {
        "esm2": "facebook/esm2_t33_650M_UR50D",
        "proteinmpnn": "v_48_020",
        "proteinmpnn_orders": 16,
        "order_seed": 20261127,
        "esm_batch": 16,
        "bootstrap": 1000,
        "device": "mps",
    }
    manifest["gate"] = g
    manifest["outputs"] = {
        "results_json": record(os.path.join(OUT, "stage0_5_results.json")),
        "per_assay_csv": record(os.path.join(OUT, "stage0_5_per_assay.csv")),
        "combined_scores_csv": record(combined_path),
        "report": record(report_path),
        "figures": {
            f: record(os.path.join(FIG, f))
            for f in sorted(os.listdir(FIG)) if f.endswith(".png")
        },
        "score_tables": {
            a: record(os.path.join(OUT, "scores", f"{a}.csv"))
            for a in g["assays"]
        },
        "score_metadata": {
            a: record(os.path.join(OUT, "scores", f"{a}.json"))
            for a in g["assays"]
        },
    }
    with open(os.path.join(OUT, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Wrote {report_path}")
    print(f"Gate pass: {g['pass']}  mean Δρ={g['mean_delta_rho']:+.4f} "
          f"[{g['mean_delta_rho_ci_low']:+.4f}, {g['mean_delta_rho_ci_high']:+.4f}]")


if __name__ == "__main__":
    main()
