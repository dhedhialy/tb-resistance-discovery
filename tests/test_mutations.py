import pytest

from tbrank.mutations import parse_mutation, split_mutation


@pytest.mark.parametrize(
    "token,gene,mut",
    [
        ("rpoB S450L", "rpoB", "S450L"),
        ("rpoB_S450L", "rpoB", "S450L"),
        ("rpoB:S450L", "rpoB", "S450L"),
        ("rrs A1401G", "rrs", "A1401G"),
        ("S450L", None, "S450L"),
        ("gyrB Q538L", "gyrB", "Q538L"),
        ("pncA G10*", "pncA", "G10*"),
        ("inhA  i21t", "inhA", "I21T"),
    ],
)
def test_parse_forms(token, gene, mut):
    g, m, err = parse_mutation(token)
    assert err is None
    assert (g, m) == (gene, mut)


@pytest.mark.parametrize("token", ["", "nonsense", "rpoB S450", "450", "rpoB"])
def test_parse_errors(token):
    _g, _m, err = parse_mutation(token)
    assert err is not None


def test_split_mutation():
    assert split_mutation("S450L") == ("S", 450, "L")
    assert split_mutation("A1401G") == ("A", 1401, "G")  # DNA-style: indistinguishable, still splits
    assert split_mutation("garbage") == (None, None, None)
