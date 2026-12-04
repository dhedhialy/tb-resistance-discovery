import json
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from tbrank.cli import main

REPO = Path(__file__).resolve().parents[1]


def test_rank_sample_file_matches_expected(tmp_path, capsys):
    out = tmp_path / "res"
    rc = main(["rank", "--file", str(REPO / "examples/sample_mutations.txt"), "-o", str(out), "--quiet"])
    assert rc == 0
    got = pd.read_csv(f"{out}.csv")
    exp = pd.read_csv(REPO / "examples/expected/sample_results.csv")
    assert_frame_equal(got, exp, check_dtype=False)

    payload = json.loads(Path(f"{out}.json").read_text())
    assert payload["n_results"] == len(exp)
    assert payload["category_counts"] == {
        "known": int((exp["evidence_category"] == "known").sum()),
        "externally_supported": int((exp["evidence_category"] == "externally_supported").sum()),
        "model_prioritized": int((exp["evidence_category"] == "model_prioritized").sum()),
        "unresolved": int((exp["evidence_category"] == "unresolved").sum()),
    }
    assert "matched-null" in payload["model_card"]["caveats"][0].lower() or "matched null" in payload["model_card"]["caveats"][0].lower()
    md = Path(f"{out}.md").read_text()
    assert "Model card" in md and "Caveats" in md


def test_rank_vcf_matches_expected(tmp_path):
    out = tmp_path / "vcf"
    rc = main(["rank", "--vcf", str(REPO / "examples/sample.vcf"), "-o", str(out), "--quiet"])
    assert rc == 0
    got = pd.read_csv(f"{out}.csv")
    exp = pd.read_csv(REPO / "examples/expected/sample_vcf_results.csv")
    assert_frame_equal(got, exp, check_dtype=False)
    assert set(got["mutation"]) == {"S450L", "S315T", "Q538L"}


def test_rank_requires_input(tmp_path, capsys):
    rc = main(["rank", "-o", str(tmp_path / "x"), "--quiet"])
    assert rc == 2


def test_watchlist_top(capsys):
    out = Path("/tmp/tbrank_test_watchlist")
    rc = main(["watchlist", "--top", "5", "-o", str(out), "--quiet"])
    assert rc == 0
    df = pd.read_csv(f"{out}.csv")
    assert len(df) == 5
    assert df["on_watchlist"].eq(1).all()
    assert set(df["evidence_category"]) <= {"known", "externally_supported", "model_prioritized"}


def test_provenance_verify(capsys):
    rc = main(["provenance", "--verify"])
    assert rc == 0
    err = capsys.readouterr().err
    assert "all bundle hashes verified" in err


def test_build_bundle_roundtrip(tmp_path, capsys):
    rc = main(["build-bundle", "--repo", str(REPO), "--out", str(tmp_path)])
    assert rc == 0
    for f in ("who_catalogue.csv", "cryptic_evidence.csv", "mutation_scores.csv", "model_card.json", "provenance.json"):
        assert (tmp_path / f).exists()
    prov = json.loads((tmp_path / "provenance.json").read_text())
    assert prov["stats"]["headline_numbers"]["n_homoplasy_genomes"] == 1037
    assert prov["stats"]["headline_numbers"]["n_cryptic_isolates"] == 12287
    # freshly built bundle must hash-match its own files
    from tbrank.evidence import EvidenceBundle

    b = EvidenceBundle(tmp_path)
    assert b.model_card["significance"]["matched_null"]["p_value"] == pytest.approx(0.0995, abs=1e-4)
