from pathlib import Path

from tbrank.vcf import CODON_TABLE, load_panel_cds, load_reference, vcf_to_mutations


def _write_fixture(tmp_path):
    # g1: + strand, positions 1-9: codon1 ATG (M1), codon2 AAA (K2), codon3 GGT (G3)
    # g2: - strand, positions 19-30: coding codon1 = revcomp(pos 28-30) = revcomp(CCA) = TGG (W1)
    seq = ["N"] * 30
    for i, b in enumerate("ATGAAAGGT"):
        seq[i] = b
    for i, b in enumerate("CCATTTGGGCCA", start=18):
        seq[i] = b
    fasta = tmp_path / "ref.fna"
    fasta.write_text(">chr1 test\n" + "".join(seq) + "\n")
    gff = tmp_path / "ref.gff"
    gff.write_text(
        "##gff-version 3\n"
        "chr1\ttest\tCDS\t1\t9\t.\t+\t0\tID=c1;gene=g1\n"
        "chr1\ttest\tCDS\t19\t30\t.\t-\t0\tID=c2;locus_tag=RvX;gene=g2\n"
    )
    vcf = tmp_path / "s.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chr1,length=30>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        # g1 K2T: pos5 (codon2 base 1) A>C -> AAA( K )->ACA( T )
        "chr1\t5\t.\tA\tC\t60\tPASS\t.\n"
        # g1 compound: two SNVs in codon3 (pos 7 and 8)
        "chr1\t7\t.\tG\tA\t60\tPASS\t.\n"
        "chr1\t8\t.\tG\tT\t60\tPASS\t.\n"
        # g2 (minus) W1R: coding first base of codon1 is genomic pos30 (T in TGG);
        # VCF is on the reference strand: REF=A ALT=T
        "chr1\t30\t.\tA\tT\t60\tPASS\t.\n"
        # indel, multi-allelic, wrong-contig
        "chr1\t3\t.\tAT\tA\t60\tPASS\t.\n"
        "chr1\t4\t.\tT\tA,G\t60\tPASS\t.\n"
        "chr2\t10\t.\tA\tT\t60\tPASS\t.\n"
    )
    return fasta, gff, vcf


def test_load_reference_and_cds(tmp_path):
    fasta, gff, _ = _write_fixture(tmp_path)
    name, seq = load_reference(fasta)
    assert name == "chr1"
    assert len(seq) == 30
    cds = load_panel_cds(gff, ["g1", "g2"])
    assert [(c["gene"], c["strand"]) for c in cds] == [("g1", "+"), ("g2", "-")]


def test_codon_translation_table():
    assert CODON_TABLE["ATG"] == "M"
    assert CODON_TABLE["TAA"] == "*"
    assert CODON_TABLE["AAA"] == "K"
    assert CODON_TABLE["CAA"] == "Q"
    assert CODON_TABLE["TGG"] == "W"
    assert CODON_TABLE["AGG"] == "R"


def test_vcf_mapping(tmp_path):
    fasta, gff, vcf = _write_fixture(tmp_path)

    class _B:
        panel_genes = ["g1", "g2"]

    muts, stats = vcf_to_mutations([vcf], fasta, gff, _B())
    assert muts == [("g1", "K2T"), ("g2", "W1R")]
    s = stats[0]
    assert s["n_variants"] == 7
    assert s["n_snv_mapped"] == 2
    assert s["n_unique_mutations"] == 2
    assert s["n_compound_codon"] == 1
    assert s["n_indel_or_mnp"] == 1
    assert s["n_multiallelic"] == 1
    assert s["n_outside_panel"] == 1  # chr2 line


def test_minus_strand_codon_math(tmp_path):
    from tbrank.vcf import _codon_at

    fasta, gff, _ = _write_fixture(tmp_path)
    _name, seq = load_reference(fasta)
    cds = load_panel_cds(gff, ["g1", "g2"])
    g2 = [c for c in cds if c["gene"] == "g2"][0]
    ci, pi, codon = _codon_at(seq, g2, 30)  # first coding base of codon 1
    assert (ci, pi) == (0, 0)
    assert codon == "TGG"  # revcomp of genomic pos 28-30 (CCA)
    ci, pi, codon = _codon_at(seq, g2, 29)
    assert (ci, pi, codon) == (0, 1, "TGG")
