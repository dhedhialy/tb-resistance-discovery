"""Map VCF SNVs inside resistance-gene CDSs to amino-acid substitutions.

Scope (documented, counted in the stats): SNVs only; indels/MNPs, multi-allelic
sites, intergenic and non-panel-gene variants are counted and skipped. A codon
hit by more than one SNV in the same VCF is skipped as compound.
"""
from __future__ import annotations

import gzip
from pathlib import Path
from typing import Dict, List, Tuple

from .evidence import EvidenceBundle

BASES = "TCAG"
AAS = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON_TABLE = {
    a + b + c: AAS[i * 16 + j * 4 + k]
    for i, a in enumerate(BASES)
    for j, b in enumerate(BASES)
    for k, c in enumerate(BASES)
}
COMP = {"A": "T", "T": "A", "C": "G", "G": "C"}
# panel gene -> GFF gene/locus identifiers that the H37Rv GFF uses
GENE_ALIASES = {
    "mmpR5": {"Rv0678"},
    "tap": {"Rv3871", "eccCb1"},
}


def _open(path: Path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


def load_reference(fasta: Path) -> Tuple[str, str]:
    name, chunks = None, []
    with open(fasta) as fh:
        for line in fh:
            if line.startswith(">"):
                if name is not None:
                    raise ValueError(f"{fasta}: expected a single-contig reference")
                name = line[1:].split()[0]
            else:
                chunks.append(line.strip())
    if name is None:
        raise ValueError(f"{fasta}: no FASTA records")
    return name, "".join(chunks).upper()


def load_panel_cds(gff: Path, panel_genes: List[str]) -> List[dict]:
    panel = set(panel_genes)
    alias_to_panel: Dict[str, str] = {}
    for gene, aliases in GENE_ALIASES.items():
        if gene in panel:
            for a in aliases:
                alias_to_panel[a] = gene
    cds = []
    with open(gff) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9 or f[2] != "CDS":
                continue
            attrs = dict(kv.split("=", 1) for kv in f[8].split(";") if "=" in kv)
            gene = attrs.get("gene")
            locus = attrs.get("locus_tag")
            panel_gene = (
                gene if gene in panel else alias_to_panel.get(gene) or alias_to_panel.get(locus)
            )
            if panel_gene is None:
                continue
            cds.append(
                {"gene": panel_gene, "start": int(f[3]), "end": int(f[4]), "strand": f[6]}
            )
    if not cds:
        raise ValueError(f"{gff}: no CDS features matched the panel genes {sorted(panel)}")
    return cds


def _codon_at(seq: str, cds: dict, pos: int) -> Tuple[int, int, str]:
    """Return (codon_index, base_index_in_codon, wildtype_codon) for 1-based pos.

    Codon index is 0-based along the coding direction, so residue = index + 1.
    """
    if cds["strand"] == "-":
        nt = cds["end"] - pos
        ci, pi = nt // 3, nt % 3
        seg_start = cds["end"] - 3 * ci - 2  # 1-based lowest coordinate of the codon
        seg = seq[seg_start - 1 : seg_start + 2]
        codon = "".join(COMP[b] for b in reversed(seg))
    else:
        off = pos - cds["start"]
        ci, pi = off // 3, off % 3
        cs = cds["start"] + ci * 3
        codon = seq[cs - 1 : cs + 2]
    return ci, pi, codon


def vcf_to_mutations(
    vcf_paths: List[Path], fasta: Path, gff: Path, bundle: EvidenceBundle
) -> Tuple[List[Tuple[str, str]], List[dict]]:
    """Return ([(gene, mutation), ...], per-file stats rows)."""
    ref_name, seq = load_reference(fasta)
    cds = load_panel_cds(gff, bundle.panel_genes)
    mutation_vcf_count: Dict[Tuple[str, str], int] = {}
    stats = []

    for path in vcf_paths:
        s = {
            "vcf": str(path),
            "n_variants": 0,
            "n_snv_mapped": 0,
            "n_indel_or_mnp": 0,
            "n_multiallelic": 0,
            "n_outside_panel": 0,
            "n_compound_codon": 0,
        }
        codon_hits: Dict[Tuple[str, int], List[Tuple[str, int, int, str, str]]] = {}
        with _open(path) as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                f = line.rstrip("\n").split("\t")
                if len(f) < 5:
                    continue
                chrom, pos, ref, alt = f[0], int(f[1]), f[3].upper(), f[4].upper()
                s["n_variants"] += 1
                if chrom != ref_name:
                    s["n_outside_panel"] += 1
                    continue
                if "," in alt:
                    s["n_multiallelic"] += 1
                    continue
                if len(ref) != 1 or len(alt) != 1 or alt not in COMP:
                    s["n_indel_or_mnp"] += 1
                    continue
                hit = next((c for c in cds if c["start"] <= pos <= c["end"]), None)
                if hit is None:
                    s["n_outside_panel"] += 1
                    continue
                ci, pi, codon = _codon_at(seq, hit, pos)
                if len(codon) != 3 or any(b not in COMP for b in codon):
                    s["n_outside_panel"] += 1
                    continue
                mut_base = COMP[alt] if hit["strand"] == "-" else alt
                mut_codon = codon[:pi] + mut_base + codon[pi + 1 :]
                wt_aa = CODON_TABLE.get(codon, "X")
                mut_aa = CODON_TABLE.get(mut_codon, "X")
                if wt_aa == "X" or wt_aa == mut_aa:
                    s["n_outside_panel"] += 1
                    continue
                codon_hits.setdefault((hit["gene"], ci), []).append(
                    (hit["gene"], ci, pos, wt_aa, mut_aa)
                )

        file_muts = set()
        for hits in codon_hits.values():
            if len(hits) > 1:
                s["n_compound_codon"] += 1
                continue
            gene, ci, _pos, wt_aa, mut_aa = hits[0]
            mutation = f"{wt_aa}{ci + 1}{mut_aa}"
            s["n_snv_mapped"] += 1
            key = (gene, mutation)
            file_muts.add(key)
            mutation_vcf_count[key] = mutation_vcf_count.get(key, 0) + 1
        s["n_unique_mutations"] = len(file_muts)
        stats.append(s)

    muts = sorted(mutation_vcf_count.keys())
    return muts, stats
