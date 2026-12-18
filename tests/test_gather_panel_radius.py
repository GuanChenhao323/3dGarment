from audit_sewn_order import levels
from gather_panel_radius import analyze, decisions, stage, witness


def graph(edges):
    counts = {}

    def port(i):
        j = counts.get(i, 0)
        counts[i] = j + 1
        return i, j

    links = [(port(a), port(b), f) for a, b, f in edges]
    return {i: max(3, n) for i, n in counts.items()}, links


def test_isolates_do_not_rule_out_a_match():
    a = graph([(1, 1, 0), (1, 2, 1), (1, 2, 0)])
    b = graph([(3, 3, 0), (3, 4, 1), (3, 4, 0)])
    b[0][0] = 3
    assert stage(a, b) == 5
    assert witness(a, b, 1, "seam") is None
    assert witness(a, b, 1, "panel") == {"pred": (), "target": (0,), "kept": 3}
    assert stage(None, b) == 0


def test_loops_and_parallel_edges():
    a = graph([(1, 2, 1), (1, 2, 1)])
    b = graph([(3, 3, 1), (4, 4, 1)])
    assert stage(a, b) == 4
    assert not witness(a, b, 1, "seam")
    assert not witness(a, b, 2, "panel")


def test_signed_disagreement_and_empty_remainder():
    a = graph([(1, 2, 1)])
    b = graph([(2, 1, 0)])
    assert stage(a, b) == 5
    assert witness(a, b, 1, "seam")["kept"] == 0
    assert witness(a, b, 1, "panel") is None
    z, _ = analyze(
        a, b, {**levels(a, b), "complete": 1, "verified": 0, "joint": 0}, True
    )
    assert z["single"] and not z["two"]


def test_panel_replacement_and_half_rule():
    a = graph([(1, 2, 1), (2, 3, 0), (3, 4, 0), (4, 5, 1)])
    b = graph([(1, 2, 1), (2, 3, 0), (3, 6, 1), (3, 6, 1)])
    assert stage(a, b) == 1
    assert witness(a, b, 2, "panel")["kept"] == 2
    c = graph([(1, 2, 1), (2, 3, 1), (2, 3, 1), (2, 3, 1)])
    d = graph([(1, 2, 1), (2, 3, 0), (2, 3, 0), (2, 3, 0)])
    z, _ = analyze(
        c, d, {**levels(c, d), "complete": 0, "verified": 0, "joint": 0}, True
    )
    assert z["loose"] and not z["two"]


def test_fixed_decision():
    def row(s, t):
        return {"scores": {"either": {"stage": 1, "single": s, "two": t}}}

    r = [row(0, 1), row(1, 1), row(0, 0)]
    assert decisions(r)["decision"] == "panels"
    assert decisions(r + [row(1, 0)])["decision"] == "stitch"
    assert decisions([row(0, 0)])["decision"] == "global"
