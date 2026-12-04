import json

import pandas as pd
import pytest

from tbrank.classify import CATEGORIES, classify, classify_many
from tbrank.evidence import EvidenceBundle

MODEL_CARD = {
    "claim_checks": {
        "overlap_check": {
            "n_normalised_overlap": 5,
            "n_homoplasy_vcf_genomes": 10,
            "pct_vcf_overlap": 50.0,
            "n_cryptic_validation_isolates": 1000,
        }
    },
    "significance": {"matched_null": {"p_value": 0.2}},
}

SCORE_COLS = [
    "gene", "residue_pos", "wt_aa", "mut_aa", "mutation", "hotspot_probability",
    "emergence_score", "on_watchlist", "overall_rank", "drug_proximity",
    "homoplasy_count", "homoplasy_alleles", "n_carriers", "tier", "label",
]


@pytest.fixture
def bundle(tmp_path):
    pd.DataFrame(
        [
            {"gene": "rpoB", "mutation": "S450L", "pred": "R", "drug": "RIF", "n_catalogue_rows": 1},
            {"gene": "inhA", "mutation": "V78A", "pred": "S", "drug": "INH", "n_catalogue_rows": 1},
            {"gene": "pncA", "mutation": "Q10R", "pred": "U", "drug": "PZA", "n_catalogue_rows": 1},
            {"gene": "gyrB", "mutation": "A538L", "pred": "U", "drug": "MXF", "n_catalogue_rows": 1},
            {"gene": "rpoB", "mutation": "L457P", "pred": "U", "drug": "RIF", "n_catalogue_rows": 1},
        ]
    ).to_csv(tmp_path / "who_catalogue.csv", index=False)

    pd.DataFrame(
        [
            # FDR-significant, direction consistent -> externally_supported
            {"gene": "gyrA", "mutation": "D94A", "tier": 1, "label": "Validated novel", "rank": 1,
             "emergence_score": 0.4, "n_carriers": 100, "n_phenotyped": 100, "resistant": 80,
             "susceptible": 20, "resistance_frac": 0.8, "odds_ratio": 5.0, "pvalue_fdr": 1e-6,
             "significant_fdr": True},
            # FDR-significant but direction inconsistent -> unresolved
            {"gene": "gyrA", "mutation": "D94C", "tier": 2, "label": "x", "rank": 2,
             "emergence_score": 0.3, "n_carriers": 10, "n_phenotyped": 10, "resistant": 0,
             "susceptible": 10, "resistance_frac": 0.0, "odds_ratio": 0.1, "pvalue_fdr": 0.01,
             "significant_fdr": True},
            # observed, not significant -> unresolved
            {"gene": "katG", "mutation": "S315N", "tier": 2, "label": "x", "rank": 3,
             "emergence_score": 0.3, "n_carriers": 20, "n_phenotyped": 20, "resistant": 9,
             "susceptible": 11, "resistance_frac": 0.45, "odds_ratio": 1.0, "pvalue_fdr": 0.4,
             "significant_fdr": False},
            # watchlist, zero carriers -> model_prioritized
            {"gene": "gyrB", "mutation": "Q538L", "tier": 4, "label": "Forecast-only", "rank": 4,
             "emergence_score": 0.23, "n_carriers": 0, "n_phenotyped": 0, "resistant": 0,
             "susceptible": 0, "resistance_frac": None, "odds_ratio": None, "pvalue_fdr": None,
             "significant_fdr": False},
        ]
    ).to_csv(tmp_path / "cryptic_evidence.csv", index=False)

    def score(gene, pos, wt, mut, ems, on_wl, rank, hs=0.5):
        return {
            "gene": gene, "residue_pos": pos, "wt_aa": wt, "mut_aa": mut,
            "mutation": f"{wt}{pos}{mut}", "hotspot_probability": hs,
            "emergence_score": ems, "on_watchlist": on_wl, "overall_rank": rank,
            "drug_proximity": 0.5, "homoplasy_count": 2, "homoplasy_alleles": 2,
            "n_carriers": 0, "tier": 4.0 if on_wl else None,
            "label": "Forecast-only" if on_wl else None,
        }

    pd.DataFrame(
        [
            score("gyrA", 94, "D", "A", 0.4, 1, 1),
            score("gyrA", 94, "D", "C", 0.3, 1, 2),
            score("katG", 315, "S", "N", 0.3, 0, None),  # observed in CRyPTIC, off-watchlist
            score("gyrB", 538, "Q", "L", 0.23, 1, 4),
            score("gyrB", 538, "A", "L", 0.2, 1, 7),  # WHO-U but also on the watchlist
            # scored but below the watchlist cutoff (emergence is NaN for non-watchlist rows
            # in the real master dataset, modelled here as NaN too)
            score("rpoB", 452, "T", "A", float("nan"), 0, None),
            score("rpoB", 453, "A", "V", 0.001, 0, None),
            # second gene carrying the same bare mutation string (ambiguity test)
            score("embB", 306, "M", "T", 0.5, 1, 5),
            score("rpoB", 306, "M", "T", 0.5, 1, 6),
            # a gene that exists in the model but with no evidence row for this substitution
            score("rpoB", 999, "A", "V", 0.001, 0, None),
        ]
    )[SCORE_COLS].to_csv(tmp_path / "mutation_scores.csv", index=False)

    (tmp_path / "model_card.json").write_text(json.dumps(MODEL_CARD))
    (tmp_path / "provenance.json").write_text(json.dumps({}))
    return EvidenceBundle(tmp_path)


def test_known_resistance(bundle):
    r = classify(bundle, "rpoB S450L")
    assert r["evidence_category"] == "known"
    assert r["who_pred"] == "R"
    assert "resistance-associated" in r["evidence_detail"]


def test_known_susceptibility_direction(bundle):
    r = classify(bundle, "inhA V78A")
    assert r["evidence_category"] == "known"
    assert "not a resistance mutation" in r["evidence_detail"]


def test_externally_supported_with_contamination_caveat(bundle):
    r = classify(bundle, "gyrA D94A")
    assert r["evidence_category"] == "externally_supported"
    assert "5/10 (50.0%)" in r["caveats"]  # numbers come from the model card
    assert r["q_value"] == 1e-6


def test_fdr_significant_but_wrong_direction_is_unresolved(bundle):
    r = classify(bundle, "gyrA D94C")
    assert r["evidence_category"] == "unresolved"
    assert "direction inconsistent" in r["evidence_detail"]


def test_observed_not_significant_is_unresolved(bundle):
    r = classify(bundle, "katG S315N")
    assert r["evidence_category"] == "unresolved"
    assert "not FDR-significant" in r["evidence_detail"]


def test_model_prioritized_watchlist(bundle):
    r = classify(bundle, "gyrB Q538L")
    assert r["evidence_category"] == "model_prioritized"
    assert r["watchlist_rank"] == 4
    assert "untestable" in r["evidence_detail"]
    assert "p=0.2000" in r["caveats"]  # matched-null caveat, value from model card


def test_who_uncertain_alone_is_unresolved(bundle):
    r = classify(bundle, "pncA Q10R")  # WHO U, no score row, not on watchlist
    assert r["evidence_category"] == "unresolved"
    assert "Uncertain" in r["evidence_detail"]


def test_who_uncertain_beats_watchlist(bundle):
    # WHO-U resolves to unresolved even when the EFM put it on the watchlist.
    r = classify(bundle, "gyrB A538L")
    assert r["evidence_category"] == "unresolved"
    assert "Uncertain (U)" in r["evidence_detail"]
    assert "also on the EFM watchlist" in r["evidence_detail"]
    assert "watchlist rank" not in r["evidence_detail"]


def test_scored_below_cutoff(bundle):
    r = classify(bundle, "rpoB T452A")  # in the model but not on the watchlist (emergence NaN)
    assert r["evidence_category"] == "unresolved"
    assert "watchlist" in r["evidence_detail"]
    r2 = classify(bundle, "rpoB A999V")  # non-watchlist with a small emergence score
    assert r2["evidence_category"] == "unresolved"
    assert "watchlist cutoff" in r2["evidence_detail"]


def test_outside_scope_and_nonsense(bundle):
    r = classify(bundle, "dnaA G100W")
    assert r["evidence_category"] == "unresolved"
    assert "outside model scope" in r["evidence_detail"]
    r2 = classify(bundle, "pncA G10*")
    assert "nonsense mutation" in r2["evidence_detail"]


def test_unknown_gene_and_mutation(bundle):
    r = classify(bundle, "xyzA Q999Z")  # gene absent from every table
    assert r["evidence_category"] == "unresolved"
    assert "outside model scope" in r["evidence_detail"]


def test_bare_mutation_disambiguation(bundle):
    r = classify(bundle, "D94A")  # only gyrA has D94A
    assert r["gene"] == "gyrA"
    ambiguous = classify(bundle, "M306T")  # both embB and rpoB carry it
    assert ambiguous["evidence_category"] == "unresolved"
    assert "ambiguous gene" in ambiguous["evidence_detail"]


def test_unparseable_query(bundle):
    r = classify(bundle, "rpoB")
    assert r["evidence_category"] == "unresolved"
    assert "cannot parse" in r["evidence_detail"]


def test_classify_many_sorting_and_dedupe(bundle):
    df = classify_many(bundle, ["gyrB Q538L", "rpoB S450L", "gyrA D94A", "rpoB S450L"])
    assert list(df["evidence_category"]) == ["known", "externally_supported", "model_prioritized"]
    assert df["rank"].tolist() == [1, 2, 3]
    assert set(df["evidence_category"]) <= set(CATEGORIES)
    assert df["query"].tolist()[0] == "rpoB S450L"
