"""
Build the residue interaction graph for the M. tuberculosis RNAP holoenzyme.

Source structure: PDB 5UHC (Lin et al., Mol Cell 2017), the Mtb transcription
initiation complex with rifampin.

Chains used (exactly one copy of each subunit, per the project specification):
    rpoA  chain A   347 residues   nodes    0 ..  346
    rpoB  chain C  1172 residues   nodes  347 .. 1518
    rpoC  chain D  1316 residues   nodes 1519 .. 2834
    total 2835 nodes

Edges: undirected C-alpha contacts at <= 8.0 A.  Unresolved residues (absent
from the crystal model) are attached to their nearest resolved sequence
neighbour so that every node is connected; they are flagged in the node table.

Outputs:
    data/structures/rpoabc_graph.npz   edge_index, edge_dist, node table arrays
    data/structures/rpoabc_nodes.csv   per-node static features
"""
import os

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDB = os.path.join(BASE, "data", "structures", "5UHC.pdb")
OUT_NPZ = os.path.join(BASE, "data", "structures", "rpoabc_graph.npz")
OUT_CSV = os.path.join(BASE, "data", "structures", "rpoabc_nodes.csv")

# (gene, chain, length, pdb_offset) in node order.
# 5UHC chain C carries a 6-residue N-terminal tag, so PDB numbering is H37Rv + 6.
# rpoA and rpoC are numbered 1:1 (verified by SEQRES alignment).
SUBMITS = [("rpoA", "A", 347, 0), ("rpoB", "C", 1172, 6), ("rpoC", "D", 1316, 0)]
CUTOFF = 8.0


def parse_ca(path):
    """chain -> {resnum: (x, y, z, resname)} for CA atoms."""
    out = {}
    with open(path) as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            if line[12:16].strip() != "CA":
                continue
            chain = line[21]
            resnum = int(line[22:26])
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            out.setdefault(chain, {})[resnum] = (*xyz, line[17:20].strip())
    return out


def main():
    ca = parse_ca(PDB)

    rows = []
    node_base = 0
    index = {}  # (gene, resnum) -> node id
    for gene, chain, length, pdb_offset in SUBMITS:
        residues = ca.get(chain, {})
        for pos in range(1, length + 1):
            node = node_base + pos - 1
            index[(gene, pos)] = node
            pdb_num = pos + pdb_offset
            if pdb_num in residues:
                x, y, z, resname = residues[pdb_num]
                rows.append(dict(node=node, gene=gene, residue_pos=pos, pdb_resnum=pdb_num,
                                 chain=chain, resname=resname, resolved=1, x=x, y=y, z=z))
            else:
                rows.append(dict(node=node, gene=gene, residue_pos=pos, pdb_resnum=pdb_num,
                                 chain=chain, resname=None, resolved=0,
                                 x=np.nan, y=np.nan, z=np.nan))
        node_base += length

    nodes = pd.DataFrame(rows)
    assert len(nodes) == 2835, len(nodes)
    assert nodes.node.is_unique

    # --- spatial edges among resolved residues -----------------------------
    res = nodes[nodes.resolved == 1].reset_index(drop=True)
    xyz = res[["x", "y", "z"]].values.astype(np.float32)
    src, dst, dist = [], [], []
    for i in range(len(res)):
        d = np.linalg.norm(xyz[i + 1:] - xyz[i], axis=1)
        j = np.where(d <= CUTOFF)[0]
        for k in j:
            a, b = int(res.node.iloc[i]), int(res.node.iloc[i + 1 + k])
            src.extend((a, b))
            dst.extend((b, a))
            dist.extend((float(d[k]), float(d[k])))

    # --- attach unresolved residues to nearest resolved sequence neighbour --
    for gene, _, length, _ in SUBMITS:
        sub = nodes[nodes.gene == gene]
        resolved_pos = set(sub.loc[sub.resolved == 1, "residue_pos"])
        for pos in sub.loc[sub.resolved == 0, "residue_pos"]:
            cands = [p for p in (pos - 1, pos + 1, pos - 2, pos + 2) if p in resolved_pos]
            if not cands:
                cands = [min(resolved_pos, key=lambda p: abs(p - pos))]
            a = index[(gene, pos)]
            b = index[(gene, cands[0])]
            src.extend((a, b))
            dst.extend((b, a))
            dist.extend((np.nan, np.nan))

    edge_index = np.array([src, dst], dtype=np.int64)
    edge_dist = np.array(dist, dtype=np.float32)
    np.savez_compressed(OUT_NPZ, edge_index=edge_index, edge_dist=edge_dist,
                        num_nodes=len(nodes))

    # --- static node features ----------------------------------------------
    # interface flag: node has at least one edge to a different subunit
    gene_of = dict(zip(nodes.node, nodes.gene))
    inter = [a for a, b in zip(src, dst) if gene_of[a] != gene_of[b]]
    nodes["interface"] = 0
    nodes.loc[nodes.node.isin(set(inter)), "interface"] = 1

    # distance to the rpoB S450L C-alpha (node for rpoB 450)
    s450 = index[("rpoB", 450)]
    s_xyz = nodes.loc[nodes.node == s450, ["x", "y", "z"]].values[0]
    d = np.linalg.norm(nodes[["x", "y", "z"]].values - s_xyz, axis=1)
    nodes["dist_to_S450"] = d

    # relative position within the subunit
    nodes["rel_position"] = nodes.groupby("gene")["residue_pos"].transform(
        lambda s: (s - 1) / max(len(s) - 1, 1))
    # node degree
    deg = np.bincount(edge_index[0], minlength=len(nodes))
    nodes["degree"] = deg

    nodes.to_csv(OUT_CSV, index=False)
    print(nodes.groupby("gene").agg(n=("node", "size"), resolved=("resolved", "sum"),
                                    interface=("interface", "sum")).to_string())
    print(f"edges (directed): {edge_index.shape[1]:,}  "
          f"mean degree {deg.mean():.1f}  max {deg.max()}")
    print("dist_to_S450 range:", np.nanmin(d), np.nanmax(d))
    print("wrote", OUT_NPZ, OUT_CSV)


if __name__ == "__main__":
    main()
