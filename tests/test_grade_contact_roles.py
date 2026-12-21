from experiments.structure.grade_contact_roles import assess, network, reverse


def test_rename_checks_direction():
    a = (("a", "b"), {("a", "b"): (1, 3), ("a", "a"): (0,)})
    b = (("y", "z"), {("y", "z"): (2, 4), ("z", "z"): (0,)})
    assert reverse(reverse((0, 1, 2, 3, 4))) == (0, 1, 2, 3, 4)
    r = assess(a, b, network(b))
    assert r["directed"] == r["kind"] == r["graph"] == 1
    b[1]["y", "z"] = (1, 4)
    r = assess(a, b, network(b))
    assert r["kind"] and not r["directed"]
    b[1]["y", "z"] = (0, 4)
    r = assess(a, b, network(b))
    assert r["graph"] and not r["kind"]


def test_panel_bijection_is_shared_across_contacts():
    a = (("a", "b", "c"), {("a", "b"): (1,), ("a", "c"): (1,)})
    b = (a[0], {("a", "b"): (1,), ("a", "c"): (2,)})
    r = assess(a, b, network(b))
    assert r["named_kind"] and not r["directed"]


def test_graph_counts():
    from tests.test_plan_evidence_tables import read

    v = {(x["scope"], x["method"]): x for x in read("contact_role_counts")}
    for r in v.values():
        assert r["named_directed"] <= r["directed"] <= r["kind"] <= r["graph"] <= r["n"]
        assert (
            r["named_directed"]
            <= r["named_kind"]
            <= r["named"]
            <= r["roster"]
            <= r["n"]
        )
        assert r["hits"] <= min(r["pred"], r["target"])
        b = {"mode": "count", "shift": "count", "fixed": "coupled"}.get(r["method"])
        if b:
            for k in ("roster", "graph", "named", "pred", "target"):
                assert r[k] == v[r["scope"], b][k]
    for r in read("contact_role_pairs"):
        k = r["metric"]
        q = v[r["scope"], r["method"]]
        c = v[r["scope"], r["control"]]
        assert r["net"] == q[k] - c[k]
        if k != "hits":
            assert r["net"] == r["rise"] - r["fall"]
        assert r["lo_ppm"] <= r["hi_ppm"]
        assert round(1e6 * r["net"] / q["n"]) == r["delta_ppm"]
