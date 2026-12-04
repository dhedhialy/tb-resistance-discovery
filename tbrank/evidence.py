"""Load the frozen, checksummed evidence bundle and look up mutations."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from .mutations import split_mutation

EVIDENCE_DIR = Path(__file__).resolve().parent / "data" / "evidence"
_REQUIRED = (
    "who_catalogue.csv",
    "cryptic_evidence.csv",
    "mutation_scores.csv",
    "model_card.json",
    "provenance.json",
)


def _key(gene: str, mutation: str) -> Tuple[str, str]:
    return (str(gene), str(mutation))


class EvidenceBundle:
    """Frozen evidence tables plus the audited model card."""

    def __init__(self, data_dir: Optional[Path] = None):
        self.dir = Path(data_dir) if data_dir else EVIDENCE_DIR
        missing = [f for f in _REQUIRED if not (self.dir / f).exists()]
        if missing:
            raise FileNotFoundError(
                f"evidence bundle incomplete in {self.dir}: missing {missing}. "
                "Run `tbrank build-bundle --repo <repo>` to (re)generate it."
            )
        self.who = pd.read_csv(self.dir / "who_catalogue.csv", dtype={"gene": str, "mutation": str})
        self.cryptic = pd.read_csv(
            self.dir / "cryptic_evidence.csv", dtype={"gene": str, "mutation": str}
        )
        self.scores = pd.read_csv(
            self.dir / "mutation_scores.csv", dtype={"gene": str, "mutation": str, "wt_aa": str, "mut_aa": str}
        )
        with open(self.dir / "model_card.json") as fh:
            self.model_card = json.load(fh)
        with open(self.dir / "provenance.json") as fh:
            self.provenance = json.load(fh)

        self._who: Dict[Tuple[str, str], dict] = {
            _key(r["gene"], r["mutation"]): r for _, r in self.who.iterrows()
        }
        self._cryptic: Dict[Tuple[str, str], dict] = {
            _key(r["gene"], r["mutation"]): r for _, r in self.cryptic.iterrows()
        }
        self._scores: Dict[Tuple[str, str], dict] = {
            _key(r["gene"], r["mutation"]): r for _, r in self.scores.iterrows()
        }

        self._who_codons = set()
        for _, r in self.who.iterrows():
            wt, pos, mut = split_mutation(r["mutation"])
            if pos is not None:
                self._who_codons.add((r["gene"], pos))

        wl = self.scores[self.scores["on_watchlist"] == 1]
        self.watchlist_rank: Dict[Tuple[str, str], int] = {}
        for _, r in wl.iterrows():
            if pd.notna(r.get("overall_rank")):
                self.watchlist_rank[_key(r["gene"], r["mutation"])] = int(r["overall_rank"])
        self.watchlist_cutoff = float(wl["emergence_score"].min()) if len(wl) else 0.0

        self._genes_by_mutation: Dict[str, set] = {}
        for df in (self.scores, self.who, self.cryptic):
            for _, r in df.iterrows():
                self._genes_by_mutation.setdefault(str(r["mutation"]), set()).add(str(r["gene"]))

    @property
    def panel_genes(self) -> List[str]:
        return sorted(self.scores["gene"].dropna().unique().tolist())

    def candidate_genes(self, mutation: str) -> List[str]:
        return sorted(self._genes_by_mutation.get(str(mutation), set()))

    def who_in_codon(self, gene: str, residue_pos: Optional[int]) -> bool:
        return residue_pos is not None and (gene, residue_pos) in self._who_codons

    def lookup(
        self, gene: str, mutation: str
    ) -> Tuple[Optional[dict], Optional[dict], Optional[dict]]:
        key = _key(gene, mutation)
        return self._who.get(key), self._cryptic.get(key), self._scores.get(key)
