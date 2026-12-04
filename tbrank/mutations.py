"""Parse mutation queries like "rpoB S450L", "rpoB_S450L", "rrs A1401G"."""
from __future__ import annotations

import re
from typing import Optional, Tuple

# protein substitution, e.g. S450L (letters uppercased at build/lookup time)
PROT_RE = re.compile(r"^([A-Z*])(\d{1,5})([A-Z*])$")
# DNA-style substitution as written in the WHO catalogue, e.g. A1401G
DNA_RE = re.compile(r"^([ACGT])(\d{1,6})([ACGT])$")
# gene-prefixed query: "rpoB S450L" / "rpoB:S450L" / "rpoB_S450L" / "rpoB|S450L"
PREFIX_RE = re.compile(r"^([A-Za-z][A-Za-z0-9]*)[\s:|_-]+([A-Za-z*]\d+[A-Za-z*])$")


def parse_mutation(token: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Return (gene, mutation, error). Gene may be None if the token is bare."""
    token = token.strip()
    if not token:
        return None, None, "empty query"
    gene: Optional[str] = None
    mut = token
    m = PREFIX_RE.match(token)
    if m:
        gene, mut = m.group(1), m.group(2)
    mut = mut.upper()
    if not (PROT_RE.match(mut) or DNA_RE.match(mut)):
        return None, None, f"cannot parse '{token}' (expected e.g. 'rpoB S450L')"
    return gene, mut, None


def split_mutation(mut: str) -> Tuple[Optional[str], Optional[int], Optional[str]]:
    """Split S450L into (wt, pos, mut_aa). Returns Nones for DNA-style entries."""
    m = PROT_RE.match(mut)
    if not m:
        return None, None, None
    return m.group(1), int(m.group(2)), m.group(3)
