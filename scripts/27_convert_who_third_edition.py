"""
Convert WHO 3rd-edition Web Annex B (xlsx) to the simple CSV the frozen
temporal runner expects (gene, mutation, residue_pos, pred, drug).

The 3rd edition is per-drug with a 5-level confidence grade and three-letter
protein notation (gyrB_p.Gln538Leu). This script:
  * keeps protein (p.) variants only (the EFM panel is residue-level),
  * maps 3-letter to 1-letter and records residue_pos from the H37Rv panel
    numbering as written in the catalogue,
  * maps FINAL CONFIDENCE GRADING to R/S/U:
       1) Assoc w R, 2) Assoc w R - Interim      -> R
       4) Not assoc w R - Interim, 5) Not assoc w R -> S
       3) Uncertain significance                 -> U
  * drops rows whose (gene, pos) is not in the 12-gene panel,
  * collapses to one row per (gene, mutation, drug), with pred=R if any drug
    grades it R (conservative: a position is positive if any drug says so).

Usage:
    python3 scripts/27_convert_who_third_edition.py \
        --xlsx data/who/raw/WHO-2026_v3.0_WebAnnexB.xlsx \
        --out data/who/who_third_edition.csv
"""
import argparse
import os

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEAT = os.path.join(BASE, "analysis", "results", "hotspot_model", "residue_hotspot_data.csv")

THREE2ONE = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q",
    "Glu": "E", "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K",
    "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W",
    "Tyr": "Y", "Val": "V", "Ter": "*",
}

GRADE_MAP = {
    "1) Assoc w R": "R",
    "2) Assoc w R - Interim": "R",
    "3) Uncertain significance": "U",
    "4) Not assoc w R - Interim": "S",
    "5) Not assoc w R": "S",
}

# The catalogue uses Rv identifiers for some panel genes.
GENE_ALIAS = {"Rv0678": "mmpR5", "Rv1258c": "tap", "Rv0005": "gyrB",
              "Rv0006": "gyrA", "Rv0667": "rpoB", "Rv1908c": "katG",
              "Rv3795": "embB", "Rv2043c": "pncA", "Rv0682": "rpsL",
              "Rv1484": "inhA", "Rv2416c": "eis", "Rv1694": "tlyA"}


def parse_protein(variant):
    """gyrB_p.Gln538Leu -> ('gyrB', 'Q538L', 538) or None."""
    if "_p." not in str(variant):
        return None
    gene, rest = str(variant).split("_p.", 1)
    import re
    m = re.match(r"([A-Za-z]{3})(\d+)([A-Za-z]{3})$", rest)
    if not m:
        return None
    wt, pos, mut = m.group(1), int(m.group(2)), m.group(3)
    if wt not in THREE2ONE or mut not in THREE2ONE:
        return None
    return gene, f"{THREE2ONE[wt]}{pos}{THREE2ONE[mut]}", pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    panel = pd.read_csv(FEAT)
    panel_keys = set(zip(panel.gene, panel.residue_pos.astype(int)))
    panel_genes = sorted(panel.gene.unique())

    raw = pd.read_excel(args.xlsx, sheet_name="Graded_Mutation_List", header=4)
    raw = raw[["drug", "Gene", "variant", "FINAL CONFIDENCE GRADING"]].dropna(subset=["variant"])
    raw["pred"] = raw["FINAL CONFIDENCE GRADING"].map(GRADE_MAP)
    raw = raw.dropna(subset=["pred"])

    rows = []
    for _, r in raw.iterrows():
        parsed = parse_protein(r["variant"])
        if not parsed:
            continue
        gene, mut, pos = parsed
        gene = GENE_ALIAS.get(gene, gene)
        if (gene, pos) not in panel_keys:
            continue
        rows.append({"gene": gene, "mutation": mut, "residue_pos": pos,
                     "pred": r["pred"], "drug": r["drug"]})
    out = pd.DataFrame(rows)
    if out.empty:
        raise SystemExit("no panel protein variants parsed; check the header row")

    # collapse per (gene, mutation, drug): R if any R, else S if any S, else U
    order = {"R": 0, "S": 1, "U": 2}
    out["_o"] = out["pred"].map(order)
    out = (out.sort_values("_o").drop_duplicates(["gene", "mutation", "drug"])
              .drop(columns="_o"))
    out = out[["gene", "mutation", "residue_pos", "pred", "drug"]].sort_values(
        ["gene", "residue_pos", "mutation", "drug"])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(out)} rows, "
          f"{out.gene.nunique()} genes, pred counts {out.pred.value_counts().to_dict()}")
    print(f"panel genes with no protein rows: "
          f"{sorted(set(panel_genes) - set(out.gene.unique()))}")


if __name__ == "__main__":
    main()
