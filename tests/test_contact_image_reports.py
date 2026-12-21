from experiments.structure import evaluate_contact_images as grade
from experiments.structure import spatial_contact_images as study
from tests.test_plan_evidence_tables import read


def test_controlled_choices():
    expected = {}
    for prefix, names in (("", ("projection",)), ("spatial_", study.ARMS)):
        tables = read(prefix + "contact_image_scores")
        pairs = read(prefix + "contact_image_pairs")
        gates = read(prefix + "contact_image_gate")
        pools = read(prefix + "contact_image_pool")
        assert len(tables) == 27 * len(names)
        assert len(pairs) == 225 * len(names)
        assert len(pools) == 3 * len(names)
        for name in names:

            def include(r, name=name):
                return r.get("input", "projection") == name

            s = {(r["support"], r["method"]): r for r in tables if include(r)}
            assert len(s) == 27
            gate = grade.decision(s)
            assert [gate if not prefix else {"input": name, **gate}] == [
                r for r in gates if include(r)
            ]
            for (t, m), r in s.items():
                assert grade.SUPPORT[t] == r["n"]
                assert (
                    r["n"]
                    == r["panel_error"]
                    + r["partner_error"]
                    + r["repeat_error"]
                    + r["graph"]
                )
                assert r["graph"] <= r["simple"] <= r["panel_count"] <= r["n"]
                assert r["named"] <= min(r["roster"], r["graph"])
                assert r["wrong_core"] <= r["n"] - r["core"]
                if m in ("count", "fixed"):
                    assert r["roster"] == s[t, "coupled"]["roster"]
                if m == "count":
                    assert r["simple"] == s[t, "coupled"]["simple"]
                if m in ("unconditional", "cross", "shift", "roster"):
                    assert all(
                        r[k] == s[t, "local"][k]
                        for k in ("roster", "panel_count", "missing", "extra")
                    )
                if m == "coupled":
                    fields = {k: v for k, v in r.items() if k != "input"}
                    if not prefix:
                        expected[t] = fields
                    assert expected[t] == fields
            for p in filter(include, pairs):
                t, k = p["support"], p["metric"]
                assert (
                    p["gain"] - p["loss"]
                    == s[t, p["method"]][k] - s[t, p["baseline"]][k]
                )
                assert (
                    round((p["gain"] - p["loss"]) * 1e6 / grade.SUPPORT[t])
                    == p["delta_ppm"]
                )
            for r in filter(include, pools):
                for k in grade.METRICS:
                    assert (
                        max(
                            s[r["support"], m][k]
                            for m in study.x.METHODS
                            if m != "shift"
                        )
                        <= r[k]
                        <= r["n"]
                    )


def test_pool_bounds():
    records = {(r["support"], r["input"]): r for r in read("spatial_contact_union")}
    assert len(records) == 6
    for r in read("spatial_contact_image_pool"):
        tag = r["support"]
        a = records[tag, "spatial"]
        b = records[tag, "combined_pool"]
        assert r["distinct"] <= a["size"] <= b["size"] <= 32 * r["n"]
        for k in grade.METRICS:
            assert r[k] <= a[k] <= b[k] <= r["n"]
