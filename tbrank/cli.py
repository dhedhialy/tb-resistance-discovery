"""tbrank command-line interface."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import List

from . import __version__
from .classify import classify_many
from .evidence import EVIDENCE_DIR, EvidenceBundle
from .report import print_summary, write_outputs

DEFAULT_REPO = Path(__file__).resolve().parents[1]


def _load_file_queries(paths: List[str]) -> List[str]:
    queries = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                queries.append(line)
    return queries


def _cmd_rank(args) -> int:
    bundle = EvidenceBundle()
    queries = list(args.mutations) + _load_file_queries(args.file)
    input_desc = []
    if args.mutations:
        input_desc.append(f"{len(args.mutations)} mutation argument(s)")
    if args.file:
        input_desc.append(f"file(s): {', '.join(args.file)}")

    if args.vcf:
        from .vcf import vcf_to_mutations

        repo = Path(args.repo) if args.repo else DEFAULT_REPO
        ref_dir = Path(args.reference_dir) if args.reference_dir else repo / "reference"
        fasta, gff = ref_dir / "H37Rv.fna", ref_dir / "H37Rv.gff"
        if not fasta.exists() or not gff.exists():
            print(f"error: reference not found in {ref_dir} (need H37Rv.fna and H37Rv.gff)", file=sys.stderr)
            return 2
        muts, stats = vcf_to_mutations([Path(v) for v in args.vcf], fasta, gff, bundle)
        print(f"\nVCF mapping (SNVs in panel-gene CDSs -> AA substitutions):")
        for s in stats:
            print(
                f"  {s['vcf']}: {s['n_variants']} variants -> {s['n_snv_mapped']} mapped SNVs "
                f"({s['n_unique_mutations']} unique); skipped: "
                f"{s['n_indel_or_mnp']} indel/MNP, {s['n_multiallelic']} multi-allelic, "
                f"{s['n_outside_panel']} outside panel, {s['n_compound_codon']} compound codon"
            )
        queries.extend(f"{g} {m}" for g, m in muts)
        input_desc.append(f"vcf(s): {', '.join(args.vcf)}")

    if not queries:
        print("error: no mutations given (pass mutations, --file, or --vcf)", file=sys.stderr)
        return 2

    df = classify_many(bundle, queries)
    if args.top:
        df = df.head(args.top).reset_index(drop=True)
        df["rank"] = range(1, len(df) + 1)
    written = write_outputs(df, Path(args.out_prefix), bundle, "; ".join(input_desc) or "cli")
    if not args.quiet:
        print_summary(df, written)
    return 0


def _cmd_watchlist(args) -> int:
    bundle = EvidenceBundle()
    wl = bundle.scores[bundle.scores["on_watchlist"] == 1].sort_values("overall_rank")
    queries = [f"{r['gene']} {r['mutation']}" for _, r in wl.iterrows()]
    df = classify_many(bundle, queries)
    if args.top:
        df = df.head(args.top).reset_index(drop=True)
        df["rank"] = range(1, len(df) + 1)
    written = write_outputs(df, Path(args.out_prefix), bundle, "EFM 305-mutation watchlist")
    if not args.quiet:
        print_summary(df, written)
    return 0


def _cmd_provenance(args) -> int:
    bundle = EvidenceBundle()
    prov = bundle.provenance
    print(json.dumps(prov, indent=2))
    if args.verify:
        ok = True
        for fname, sha in prov.get("bundle_files", {}).items():
            path = bundle.dir / fname
            if not path.exists():
                print(f"MISSING {fname}", file=sys.stderr)
                ok = False
                continue
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            status = "ok" if actual == sha else "MISMATCH"
            if actual != sha:
                ok = False
            print(f"{status:8} {fname}", file=sys.stderr)
        print("provenance: " + ("all bundle hashes verified" if ok else "VERIFICATION FAILED"), file=sys.stderr)
        return 0 if ok else 1
    return 0


def _cmd_build_bundle(args) -> int:
    from .build_bundle import build_bundle

    repo = Path(args.repo) if args.repo else DEFAULT_REPO
    out_dir = Path(args.out) if args.out else EVIDENCE_DIR
    prov = build_bundle(repo, out_dir)
    print(f"evidence bundle written to {out_dir}")
    print(json.dumps(prov["stats"]["headline_numbers"], indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="tbrank",
        description=(
            "Rank M. tuberculosis mutations by evidence category "
            "(known / externally_supported / model_prioritized / unresolved) using the "
            "frozen, audited evidence bundle."
        ),
    )
    p.add_argument("--version", action="version", version=f"tbrank {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    rp = sub.add_parser("rank", help="rank user-supplied mutations and/or a VCF")
    rp.add_argument("mutations", nargs="*", help="e.g. 'rpoB S450L' (gene optional if unambiguous)")
    rp.add_argument("--file", "-f", action="append", default=[], metavar="TXT", help="one mutation per line (repeatable)")
    rp.add_argument("--vcf", action="append", default=[], metavar="VCF", help="VCF or VCF.gz (repeatable)")
    rp.add_argument("--out-prefix", "-o", default="tbrank_results", help="writes PREFIX.{csv,json,md}")
    rp.add_argument("--top", type=int, default=None, help="keep only the top N results")
    rp.add_argument("--reference-dir", default=None, help="dir with H37Rv.fna/.gff (default <repo>/reference)")
    rp.add_argument("--repo", default=None, help="pipeline repo root (default: package parent)")
    rp.add_argument("--quiet", action="store_true")
    rp.set_defaults(func=_cmd_rank)

    wp = sub.add_parser("watchlist", help="rank the EFM 305-mutation watchlist")
    wp.add_argument("--out-prefix", "-o", default="tbrank_watchlist")
    wp.add_argument("--top", type=int, default=None)
    wp.add_argument("--quiet", action="store_true")
    wp.set_defaults(func=_cmd_watchlist)

    pp = sub.add_parser("provenance", help="show data provenance (and verify bundle hashes)")
    pp.add_argument("--verify", action="store_true", help="recompute SHA-256 of bundle files")
    pp.set_defaults(func=_cmd_provenance)

    bp = sub.add_parser("build-bundle", help="(re)generate the evidence bundle from pipeline outputs")
    bp.add_argument("--repo", default=None, help="pipeline repo root (default: package parent)")
    bp.add_argument("--out", default=None, help="output dir (default: tbrank/data/evidence)")
    bp.set_defaults(func=_cmd_build_bundle)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
