from fractions import Fraction

import pytest
from paired_program_peers import canonical, graph, rebind
from program_peer_tables import FIELDS, collisions, conflict, summarize


def test_named_key_and_direction():
    a, b, c, d = [["a", 0], ["b", 1], ["a", 1], ["a", 2]]
    g = {
        "meta": {"n_panels": 2, "n_stitches": 2},
        "panels": [{"name": s, "edges": [0, 1, 2]} for s in ("a", "b")],
        "stitches": [[a, b, 1], [c, d, 0]],
    }
    h = {**g, "panels": g["panels"][::-1], "stitches": [[d, c, 0], [b, a, 1]]}
    ops = [["gather", b, a, 1.4], ["seam_equal", c, d]]
    assert graph(h) == graph(g)
    assert canonical(rebind(h, ops)) == canonical(ops)
    assert rebind(h, ops) == [["gather", b, a, 1.4], ["seam_equal", d, c]]
    assert graph({**h, "stitches": [[d, c, 1], [b, a, 1]]}) != graph(g)
    assert graph(
        {**h, "panels": h["panels"] + [{"name": "c", "edges": [0, 1, 2]}]}
    ) != graph(g)
    assert canonical(ops) != canonical([["gather", a, b, 1.4], ops[1]])
    with pytest.raises(ValueError):
        rebind(g, ops[:1])


def test_conflict_boundaries():
    a = ["ease", "left", 0, 27]
    b = ["ease", "left", Fraction(1, 4), 27]
    assert conflict(a, b) is None
    assert conflict(a, [*b[:3], 28]) == "value"
    assert conflict(a, ["ease", "right", 0, 27]) == "donor"
    assert conflict(a, ["gather", "left", 1.2, 27]) == "kind"
    assert conflict(["gather", "x", 1.25, 100], ["gather", "x", 1.5, 100]) == "value"
    assert (
        conflict(["seam_equal", None, None, 45], ["seam_equal", None, None, 900])
        is None
    )


def test_unordered_pair_count():
    def example(v):
        return {
            "requests": {
                "a": ["ease", "x", v, 200],
                "b": ["gather", "y", 1.1 + v, 200],
            },
            "scores": {"emitted": {"full_rule": 1, "verified": 1, "joint": 0}},
        }

    r = collisions({"key": [example(0), example(0.1), {"requests": {}}]})[0]
    assert (
        r["pairs"] == r["conflict"] == r["value"] == r["full_rule"] == 1
        and r["joint"] == 0
    )


def test_donor_multiplicity_and_fallback():
    miss = dict.fromkeys(FIELDS, 0)
    hit = {**miss, "full_rule": 1}
    scores = {"equal": miss, "procedure": miss, "emitted": hit, "new_0": miss}
    a = {"scores": scores, "owners": {"2": "new_0", "3": "new_0", "4": "emitted"}}
    b = {"scores": scores, "owners": {}}
    total, delta = summarize([a, b])
    assert total["peer"]["full_rule"] == Fraction(4, 3)
    assert delta["full_rule", "higher"] == Fraction(2, 3)
