from experiments.structure.neighborhood_exact import Refined


def test_refinement_preserves_multiplicity_and_renaming():
    c = Refined()
    a = c.graph_id("abcd", ["ab", "ba", "bb"])
    assert a == c.graph_id("zyxw", ["xy", "yy", "yx"])
    assert a != c.graph_id("zyx", ["xy", "yy", "yx"])
    assert a != c.graph_id("zyxw", ["xy", "yy"])
    # Same regular colors, but triangular prism and K3,3 are nonisomorphic.
    b = c.graph_id("abcdef", ["ab", "bc", "ac", "de", "ef", "df", "ad", "be", "cf"])
    assert b != c.graph_id("abcdef", [x + y for x in "abc" for y in "def"])
