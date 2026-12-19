from audit_panel_stars import assess_panels
from compare_visible_repairs import pair


def test_one_extra_stitch_blocks_only_its_panel():
    a = (("A", 0), ("B", 0))
    b = (("A", 1), ("A", 2))
    e = (("A", 3), ("C", 0))
    target = {pair(*a), pair(*b)}
    links = [a, b, None]
    z = assess_panels(target, [a, b, e], links, links, target, set(), set(), 0)
    assert z["passed"] == ["B"]


def test_cut_geometry_and_requests_are_distinct():
    a = (("A", 0), ("B", 0))
    b = (("B", 1), ("B", 2))
    gt = [a, b]
    s = {pair(*a), pair(*b)}

    def check(after=gt, hits=s, over=frozenset(), own=frozenset(), cut=0):
        return assess_panels(s, gt, gt, after, hits, over, own, cut)

    assert check(after=[a, b[::-1]])["stable"] == ["A"]
    assert check(hits=set())["passed"] == []
    assert len(check(hits=set())["geometry"]) == 2
    assert check(own={pair(*b)})["passed"] == ["A"]
    assert check(over={pair(*a)})["geometry"] == []
    assert len(check(cut=1)["self_ok"]) == 2 and not check(cut=1)["passed"]


def test_descending_serialization_preserves_incident_panels_and_endpoint_order():
    target = [(("m", 0), ("n", 1)), (("m", 1), ("m", 2))]
    keys = {pair(*t) for t in target}
    generated = [(("Z", 2), ("B", 1)), (("Z", 3), ("Z", 0))]
    outcome = assess_panels(keys, generated, target, target, keys, set(), set(), 0)
    assert set(outcome["passed"]) == {"m", "n"}
    after = [target[0][::-1], target[1]]
    assert not assess_panels(keys, generated, target, after, keys, set(), set(), 0)[
        "stable"
    ]


def test_end_counts_reject_extra_or_missing_and_handle_self_loops():
    from check_panel_stars import complete

    edges = [(("B", 0), ("A", 1)), (("A", 0), ("A", 2))]
    target = {pair(*e) for e in edges}
    stitches = [(*e, 0) for e in edges]
    links = [{"source": "gt_match", "gt": e} for e in edges]
    assert complete(target, stitches, links) == {"A", "B"}
    assert complete(target, stitches[:1], links[:1]) == {"B"}
    assert complete(
        target, stitches + [(("C", 0), ("B", 2), 1)], links + [{"source": "unmatched"}]
    ) == {"A"}
