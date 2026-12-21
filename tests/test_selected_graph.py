from experiments.structure import grade_selected_graph as g


def test_budget_and_selected():
    matches = [dict.fromkeys(g.stage.prior.FIELDS, int(i == 6)) for i in range(10)]
    v = g.measures({"full": list(range(10)), "single": [3], "first": [6]}, matches)
    assert (
        v["full"]["first_hit"] == 7
        and v["full"]["sixteen"] == 1
        and not v["full"]["four"]
    )
    assert not v["single"]["available"] and v["first"]["graph"]
    row = {
        "ordered": {"y": {"common": 1}},
        "positions": {"a": ["x", "y"], "b": ["y", "x"]},
    }
    assert not g.choice(row, "a")
    assert (
        g.choice(row, "b") == g.choice(row, "all") == g.choice(row, "complete") == ["y"]
    )


def test_selector_gate():
    data = [
        {"support": t, "method": m, "graph": v}
        for t, m, v in (
            ("novel", "star", 8),
            ("novel", "coupled", 6),
            ("novel", "pair", 7),
            ("novel", "shift", 1),
            ("all", "star", 321),
            ("all", "coupled", 321),
        )
    ]
    assert g.decision(data)["advance"] == 1
    data[2]["graph"] = 8
    assert not g.decision(data)["advance"]


def test_selected_graph_reports():
    from tests.test_plan_evidence_tables import read

    rows = read("selected_graphs")
    s = {(r["support"], r["method"]): r for r in rows}
    assert len(s) == len(rows) == 21 and read("selected_gate") == [g.decision(rows)]
    earlier = {(r["support"], r["method"]): r for r in read("ranked_graphs")}
    base = {
        r["support"]: r for r in read("recombined_graphs") if r["method"] == "coupled"
    }
    for (tag, m), r in s.items():
        assert r["n"] == g.SUPPORT[tag]
        assert r["gain"] - r["loss"] == r["graph"] - base[tag]["graph"]
        assert r["graph"] <= r["four"] <= r["sixteen"] <= r["available"] <= r["n"]
        if m in ("coupled", "prior"):
            other = base[tag] if m == "coupled" else earlier[tag, "star_first"]
            assert r["available"] == r["graph"] == other["graph"]
        else:
            assert (
                r["available"]
                == earlier[tag, "original" if m == "original" else "star"]["graph"]
            )
    order = {(r["method"], r["budget"]): r for r in read("selected_order")}
    union = next(r for r in read("ranked_order") if r["method"] == "star")
    for (m, k), r in order.items():
        assert (
            r["common"]
            <= r["full"]
            <= r["direction"]
            <= r["kind"]
            <= r["oriented"]
            <= r["graph"]
        )
        assert (
            r["graph"]
            == s["novel", m][{1: "graph", 4: "four", 16: "sixteen", 64: "available"}[k]]
        )
        if k == 64 and m in ("star", "degree", "pair", "shift"):
            assert all(r[t] == union[t] for t in g.ORDER)
        assert bool(r["common"]) == (0 < r["common_rank"] <= k)
    geometry = read("selected_geometry")
    assert len(geometry) == 72
    for r in geometry:
        assert r["n"] == 42 and 0 <= r["exact_joint"] <= r["joint"] <= min(
            r["full_rule"], r["verified"], r["self_pass"]
        )
        assert r["complete"] <= r["valid"] <= r["matched_graph"] <= r["n"]
        if r["selection"] == "all":
            assert (
                r["matched_graph"] == union["graph"]
                and r["candidates"] == union["candidates"]
            )
        elif r["selection"] == "complete":
            assert r["matched_graph"] == union["common"]
        else:
            assert r["matched_graph"] == s["novel", r["selection"]]["graph"]


def test_joint_diagnosis_and_figure():
    from xml.etree import ElementTree

    from experiments.structure.plot_graph_selection import ROOT, figure
    from tests.test_plan_evidence_tables import read

    d = read("selected_diagnosis")
    assert [r["head"] for r in d] == ["free", "direct"]
    complete = {
        (r["head"], r["method"]): r
        for r in read("selected_geometry")
        if r["selection"] == "complete"
    }
    for r in d:
        assert r["matched"] == r["stitches"] == 53
        assert (
            r["same"] == r["replay"] == 1
            and r["reassigned_panels"] == r["isolated"] == r["fixed"] == 0
        )
        assert r["f1_ppm"] == 1000000 and r["iou_ppm"] in (778736, 780333)
        x = complete[r["head"], "program"]
        assert all(
            r[t] == x[t] == 1
            for t in (
                "valid",
                "complete",
                "verified",
                "t2",
                "joint",
                "self_pass",
                "full_rule",
            )
        )
        assert (
            not complete[r["head"], "raw"]["verified"]
            and not complete[r["head"], "equal"]["verified"]
        )
        assert (
            complete[r["head"], "mode"]["verified"]
            and not complete[r["head"], "mode"]["joint"]
        )
    svg = figure()
    ElementTree.fromstring(svg)
    assert (ROOT / "paper" / "graph_selection.svg").read_text(encoding="utf8") == svg


def test_selection_replay(monkeypatch):
    import numpy as np

    from experiments.structure import replay_contact_selection as replay

    vals = [1.0, 1e-16, -1.0, 0.125]
    cols = {(m, (i,), 1): i for m in range(3) for i in range(4)}
    terms = list(cols)
    monkeypatch.setattr(replay.s.x, "unpack", lambda v: ({}, {}))
    monkeypatch.setattr(replay.s, "tokens", lambda *args: terms)
    fit = cols, np.array(vals)[:, None]
    x = replay.score({}, fit, 0)
    terms.reverse()
    assert x == replay.score({}, fit, 0) == [-3.875] * 3
    new = {"graphs": [{"id": 1}], "extra": {"star": [0]}}
    chosen = replay.predict(new, {"original": [{"id": 2}]}, fit, 0)
    assert chosen["ranks"]["star"] == [1, 0] and chosen["ranks"]["original"] == [0]


def test_canonical_choices():
    from tests.test_plan_evidence_tables import read

    rows = read("canonical_changes")
    assert [r["method"] for r in rows] == [
        "pair",
        "degree",
        "star",
        "shift",
        "original",
    ]
    assert sum(r["candidates"] for r in rows) == 43079
    assert [r["first"] for r in rows] == [0, 1, 0, 1, 0]
    for r in rows:
        assert r["hits_changed"] == 0
        assert max(r["first"], r["four"], r["sixteen"]) <= r["ranking"] <= 500
