"""Evidence-category assignment for a single mutation.

Decision tree (first match wins):
  1. WHO 2023 catalogue, resistance-associated (pred R)          -> known
  2. WHO 2023 catalogue, susceptibility-associated (pred S)      -> known (direction: not resistance)
  3. CRyPTIC FDR q<0.05, >=50% of carriers resistant            -> externally_supported
  4. CRyPTIC FDR q<0.05, direction inconsistent (<50% R)        -> unresolved
  5. WHO 2023 catalogue, Uncertain (pred U)                     -> unresolved
  6. On the EFM 305-mutation watchlist                           -> model_prioritized
  7. Scored by EFM below the watchlist cutoff                   -> unresolved
  8. Outside the model scope (gene / non-SNV-accessible)         -> unresolved
"""
from __future__ import annotations

import math
from typing import Optional

import pandas as pd

from .evidence import EvidenceBundle
from .mutations import parse_mutation, split_mutation

CATEGORIES = ("known", "externally_supported", "model_prioritized", "unresolved")
CATEGORY_ORDER = {c: i for i, c in enumerate(CATEGORIES)}

def _contamination_caveat(bundle: EvidenceBundle) -> str:
    ov = bundle.model_card["claim_checks"]["overlap_check"]
    return (
        f"CRyPTIC support is not fully independent: {ov['n_normalised_overlap']}/"
        f"{ov['n_homoplasy_vcf_genomes']} ({ov['pct_vcf_overlap']}%) homoplasy VCF genomes "
        "overlap the CRyPTIC validation isolates (rigorous_metrics.json overlap_check)."
    )


def _matched_null_caveat(bundle: EvidenceBundle) -> str:
    p = bundle.model_card["significance"]["matched_null"]["p_value"]
    return (
        f"Model scores are hypothesis-generating: the pre-registered matched null fails "
        f"(p={p:.4f}; gene x homoplasy-decile matched)."
    )

OUTPUT_COLUMNS = [
    "rank",
    "query",
    "gene",
    "mutation",
    "evidence_category",
    "evidence_detail",
    "who_pred",
    "who_drug",
    "codon_known_who",
    "cryptic_drug",
    "n_carriers",
    "n_phenotyped",
    "resistant",
    "susceptible",
    "resistance_frac",
    "odds_ratio",
    "q_value",
    "fdr_significant",
    "pipeline_tier",
    "pipeline_tier_label",
    "emergence_score",
    "hotspot_score",
    "watchlist_rank",
    "on_watchlist",
    "homoplasy_count",
    "homoplasy_alleles",
    "drug_proximity",
    "caveats",
]


def _clean(v):
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    if v is pd.NA:
        return None
    return v


def _fmt_frac(x: Optional[float]) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.0%}"


def _cryptic_detail(row: dict) -> str:
    n = int(row.get("n_carriers") or 0)
    nphen = int(row.get("n_phenotyped") or 0)
    frac = row.get("resistance_frac")
    if nphen == 0:
        return f"observed in {n} carrier(s) in CRyPTIC but no phenotype data (blind spot)"
    if frac is not None and not pd.isna(frac) and frac < 0.3:
        return f"observed in {n} CRyPTIC carriers, {_fmt_frac(frac)} resistant - likely polymorphism"
    if n < 5:
        return f"observed in {n} CRyPTIC carriers - underpowered"
    return f"observed in {n} CRyPTIC carriers, {_fmt_frac(frac)} resistant - not FDR-significant"


def classify(bundle: EvidenceBundle, query: str) -> dict:
    gene, mutation, err = parse_mutation(query)
    row = {c: None for c in OUTPUT_COLUMNS}
    row["query"] = query
    row["caveats"] = ""

    if err:
        row["evidence_category"] = "unresolved"
        row["evidence_detail"] = err
        return row

    if gene is None:
        cands = bundle.candidate_genes(mutation)
        if len(cands) == 1:
            gene = cands[0]
        elif not cands:
            row["evidence_category"] = "unresolved"
            row["evidence_detail"] = (
                f"{mutation}: unknown gene and mutation not found in any evidence table"
            )
            return row
        else:
            row["evidence_category"] = "unresolved"
            row["evidence_detail"] = (
                f"{mutation}: ambiguous gene ({', '.join(cands)}); re-run with an explicit gene"
            )
            return row

    who, cry, score = bundle.lookup(gene, mutation)
    wt, pos, mut_aa = split_mutation(mutation)
    caveats = []
    row.update(
        gene=gene,
        mutation=mutation,
        codon_known_who=bundle.who_in_codon(gene, pos),
    )

    if who is not None:
        row["who_pred"] = who["pred"]
        row["who_drug"] = who["drug"]

    if score is not None:
        row.update(
            emergence_score=_clean(score.get("emergence_score")),
            hotspot_score=_clean(score.get("hotspot_probability")),
            on_watchlist=int(score.get("on_watchlist") or 0),
            homoplasy_count=_clean(score.get("homoplasy_count")),
            homoplasy_alleles=_clean(score.get("homoplasy_alleles")),
            drug_proximity=_clean(score.get("drug_proximity")),
            pipeline_tier=_clean(score.get("tier")),
            pipeline_tier_label=_clean(score.get("label")),
        )
    wl_rank = bundle.watchlist_rank.get((gene, mutation))
    if wl_rank is not None:
        row["watchlist_rank"] = wl_rank

    if cry is not None:
        sig = bool(cry.get("significant_fdr"))
        frac = cry.get("resistance_frac")
        frac = None if frac is None or pd.isna(frac) else float(frac)
        row.update(
            cryptic_drug=cry.get("drug"),
            n_carriers=int(cry.get("n_carriers") or 0),
            n_phenotyped=int(cry.get("n_phenotyped") or 0),
            resistant=int(cry.get("resistant") or 0),
            susceptible=int(cry.get("susceptible") or 0),
            resistance_frac=frac,
            odds_ratio=_clean(cry.get("odds_ratio")),
            q_value=_clean(cry.get("pvalue_fdr")),
            fdr_significant=sig,
        )

    # 1-2. WHO catalogue
    if who is not None and who["pred"] == "R":
        row["evidence_category"] = "known"
        row["evidence_detail"] = f"WHO 2023 catalogue: resistance-associated ({who['drug']})"
        return row
    if who is not None and who["pred"] == "S":
        row["evidence_category"] = "known"
        row["evidence_detail"] = (
            f"WHO 2023 catalogue: associated with susceptibility ({who['drug']}) - "
            "not a resistance mutation"
        )
        return row

    # 3-4. CRyPTIC external support
    if row["fdr_significant"]:
        if (row["resistance_frac"] or 0) >= 0.5:
            row["evidence_category"] = "externally_supported"
            row["evidence_detail"] = (
                f"CRyPTIC ({row['n_carriers']} carriers, {row['n_phenotyped']} phenotyped): "
                f"{_fmt_frac(row['resistance_frac'])} resistant, "
                f"q={row['q_value']:.3g} ({row['cryptic_drug']})"
            )
            caveats.append(_contamination_caveat(bundle))
            if row["codon_known_who"]:
                caveats.append(
                    "Substitution is novel vs WHO but sits at a WHO-listed resistance codon; "
                    "70.8% of the published novel top-24 are recoverable by the same-codon rule."
                )
            row["caveats"] = "; ".join(caveats)
            return row
        else:
            row["evidence_category"] = "unresolved"
            row["evidence_detail"] = (
                f"CRyPTIC FDR-significant association but direction inconsistent "
                f"({_fmt_frac(row['resistance_frac'])} of {row['n_carriers']} carriers resistant)"
            )
            caveats.append(_contamination_caveat(bundle))
            row["caveats"] = "; ".join(caveats)
            return row

    # 5. WHO 2023 catalogue, Uncertain -> unresolved regardless of any EFM score
    if who is not None and who["pred"] == "U":
        row["evidence_category"] = "unresolved"
        detail = (
            f"listed in the WHO 2023 catalogue as Uncertain (U) for {who['drug']}"
        )
        if row["n_carriers"]:
            detail += "; " + _cryptic_detail(
                {"n_carriers": row["n_carriers"], "n_phenotyped": row["n_phenotyped"],
                 "resistance_frac": row["resistance_frac"]}
            )
            caveats.append(_contamination_caveat(bundle))
        if row["on_watchlist"]:
            detail += (
                f"; also on the EFM watchlist (rank {row['watchlist_rank']}, "
                f"emergence {row['emergence_score']:.3f})"
            )
            caveats.append(_matched_null_caveat(bundle))
        row["evidence_detail"] = detail
        row["caveats"] = "; ".join(caveats)
        return row

    # 6. EFM watchlist
    if row["on_watchlist"]:
        row["evidence_category"] = "model_prioritized"
        detail = (
            f"EFM watchlist rank {row['watchlist_rank']}, "
            f"emergence {row['emergence_score']:.3f}, hotspot {row['hotspot_score']:.3f}"
        )
        if row["n_carriers"]:
            detail += "; " + _cryptic_detail(
                {"n_carriers": row["n_carriers"], "n_phenotyped": row["n_phenotyped"],
                 "resistance_frac": row["resistance_frac"]}
            )
        else:
            n_iso = bundle.model_card["claim_checks"]["overlap_check"]["n_cryptic_validation_isolates"]
            detail += f"; 0 carriers in the {n_iso:,}-isolate CRyPTIC panel (untestable today)"
        row["evidence_detail"] = detail
        caveats.append(_matched_null_caveat(bundle))
        row["caveats"] = "; ".join(caveats)
        return row

    # 7-8. Unresolved: observed, scored, or out of scope
    row["evidence_category"] = "unresolved"
    if row["n_carriers"]:
        row["evidence_detail"] = _cryptic_detail(
            {"n_carriers": row["n_carriers"], "n_phenotyped": row["n_phenotyped"],
             "resistance_frac": row["resistance_frac"]}
        )
        caveats.append(_contamination_caveat(bundle))
    elif score is not None:
        ems = row["emergence_score"]
        hs = row["hotspot_score"]
        score_txt = (
            f"emergence {ems:.4f} < watchlist cutoff {bundle.watchlist_cutoff:.4f}"
            if ems is not None
            else f"residue hotspot score {hs:.3f}, substitution not enumerated on the watchlist"
        )
        row["evidence_detail"] = (
            f"scored by EFM ({score_txt}); no WHO or CRyPTIC evidence"
        )
        caveats.append(_matched_null_caveat(bundle))
    elif mut_aa == "*":
        row["evidence_detail"] = (
            "nonsense mutation: stop codons were excluded from the EFM substitution "
            "enumeration, so no model score exists; nonsense variants (e.g. in pncA) are "
            "established resistance mechanisms - check the WHO catalogue directly"
        )
    else:
        row["evidence_detail"] = (
            f"outside model scope: '{gene}' is not in the 12-gene panel or "
            f"{mutation} is not SNV-accessible from the H37Rv codon"
        )
    row["caveats"] = "; ".join(caveats)
    return row


def classify_many(bundle: EvidenceBundle, queries: list) -> pd.DataFrame:
    seen = set()
    rows = []
    for q in queries:
        q = str(q).strip()
        if not q or q.startswith("#"):
            continue
        row = classify(bundle, q)
        dedupe = (row["gene"], row["mutation"]) if row["gene"] else ("", row["query"])
        if dedupe in seen:
            continue
        seen.add(dedupe)
        rows.append(row)
    df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    if df.empty:
        return df
    df = df.drop(columns=["rank"])
    df["_cat"] = df["evidence_category"].map(CATEGORY_ORDER)
    df["_ems"] = pd.to_numeric(df["emergence_score"], errors="coerce").fillna(-1)
    df["_nc"] = pd.to_numeric(df["n_carriers"], errors="coerce").fillna(-1)
    df = df.sort_values(["_cat", "_ems", "_nc", "gene", "mutation"], ascending=[True, False, False, True, True])
    df = df.drop(columns=["_cat", "_ems", "_nc"]).reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))
    return df
