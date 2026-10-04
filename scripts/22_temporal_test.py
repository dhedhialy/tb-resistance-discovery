"""Temporal (time-ordered) test — PROTOCOL.md §9 / item 3 of the review.

Train on residues that were already resistance-associated in an earlier WHO
catalogue, then ask how highly the residues/mutations *added later* rank. This
is the only test that earns the word "forecast".

BLOCKED unless the pinned catalogues are present:
  data/who/who_2021_mutations.csv
  data/who/who_2023_mutations.csv
Each with columns: gene, mutation   (e.g. rpoB,S450L) or gene, residue_pos.

With no 2021 catalogue in the repo, the script reports BLOCKED and exits 0 so it
never silently fabricates a temporal result.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
WHO_DIR = BASE / "data/who"
OUT = BASE / "analysis/results/rigorous"
csv21, csv23 = WHO_DIR / "who_2021_mutations.csv", WHO_DIR / "who_2023_mutations.csv"

spec = importlib.util.spec_from_file_location("re19", BASE / "scripts/19_rigorous_eval.py")
re19 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(re19)


def residue_set(path: Path) -> set[tuple[str, int]]:
    df = pd.read_csv(path)
    if {"gene", "residue_pos"} <= set(df.columns):
        return set(map(tuple, df[["gene", "residue_pos"]].astype({"residue_pos": int}).values))
    out = set()
    for _, r in df.iterrows():
        m = re.search(r"([A-Za-z0-9]+)[ _]([A-Z])(\d+)", f"{r['gene']} {r['mutation']}")
        if m:
            out.add((m.group(1), int(m.group(3))))
    return out


def main() -> None:
    if not (csv21.exists() and csv23.exists()):
        print("BLOCKED: temporal test needs pinned WHO catalogues at")
        print(f"  {csv21.relative_to(BASE)}\n  {csv23.relative_to(BASE)}\n"
              "These are not in the repo. Supply them to run the test described "
              "in PROTOCOL.md §9.")
        return

    old = residue_set(csv21)
    new = residue_set(csv23) - old
    df = pd.read_csv(re19.FEAT_CSV).dropna(subset=re19.FEATURES).reset_index(drop=True)
    y = np.array([1 if (g, p) in old else 0 for g, p in zip(df["gene"], df["residue_pos"])])
    folds = re19.blocked_folds(df, y)
    oof = re19.full_model_oof(df, y, folds)
    order = np.argsort(-oof)
    rank = np.empty(len(df), dtype=int)
    rank[order] = np.arange(1, len(df) + 1)

    later = np.array([1 if (g, p) in new else 0 for g, p in zip(df["gene"], df["residue_pos"])])
    later_ranks = rank[later == 1]
    n = int(later.sum())
    result = {
        "who_2021_positives": len(old),
        "later_added_positives": n,
        "later_median_rank": float(np.median(later_ranks)) if n else None,
        "later_in_top_20": int((later_ranks <= 20).sum()),
        "later_in_top_50": int((later_ranks <= 50).sum()),
        "later_ranks": later_ranks.tolist(),
        "note": "OOF scores from a model trained only on WHO-2021 positives.",
    }
    if n:
        rng = np.random.default_rng(42)
        null = []
        all_idx = np.arange(len(df))
        for _ in range(1000):
            fake = rng.choice(all_idx, n, replace=False)
            null.append(np.median(rank[fake]))
        result["median_rank_permutation_p"] = float(
            (np.sum(np.array(null) <= np.median(later_ranks)) + 1) / 1001)
    (OUT / "temporal_test.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
