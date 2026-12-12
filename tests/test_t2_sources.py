import pytest
from replay_t2_sources import counts, decompose, verify
from score_stitch_program import parse_output

from sewable.gen.stitch_program import compact


def test_coverage():
    r = decompose(1, 1, 0, 4, 12, 1, 0)
    assert r["gate_loss"] and not r["independent"]
    r = decompose(1, 1, 1, 4, 12, 1, 0)
    assert (
        r["partial"]
        and r["extra_stitch"]
        and r["missing_reference"]
        and not r["strict"]
    )
    r = decompose(0, 1, 4, 4, 4, 1, 0)
    assert r["transfer_only"] and r["cut_failure"]
    assert decompose(1, 1, 4, 4, 4, 0, 1)["verified"]
    with pytest.raises(ValueError):
        decompose(1, 1, 1, 2, 1, 0, 1)


def test_pair_integrity():
    assert counts([1] * 6, [0] * 6)["exact_p_ppb"] == 31250000
    assert counts([0, 1], [0, 1])["exact_p_ppb"] == 1000000000
    assert counts([1] * 2000, [0] * 1000 + [1] * 1000)["higher"] == 1000
    for x, y in (([1], []), ([1], [None]), ([], [])):
        with pytest.raises(ValueError):
            counts(x, y)


def test_relabel_same_geometry():
    from edge_program import meta

    names = ["a", "b"]
    stitches = [[["a", 0], ["b", 0], 1]]
    panels = [
        {
            "name": n,
            "verts": [[0, 0], [w, 0], [w, 55], [0, 55]],
            "edges": [["line"]] * 4,
            "place": [0] * 6,
        }
        for n, w in zip(names, (150, 100), strict=True)
    ]
    p = parse_output(
        compact(
            {"panels": panels, "stitches": stitches, "meta": meta(names, stitches)}
        ),
        "geometry",
    )[0]
    before = [v.vertices.tobytes() for v in p.panels.values()]
    assert verify(p, [])[0] == 0
    assert verify(p, [["gather", ["a", 0], ["b", 0], 1.5]])[0] == 1
    from solve_local_seam_graph import residual

    reversed_op = ["gather", ["b", 0], ["a", 0], 1.5]
    outcome = verify(p, [reversed_op])
    assert outcome[0] == 1 and outcome[3] == 1
    assert residual(p, reversed_op) > 3
    assert before == [v.vertices.tobytes() for v in p.panels.values()]
