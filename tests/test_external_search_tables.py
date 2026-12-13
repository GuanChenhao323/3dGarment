"""All published search denominators and the nested prefix tests."""

from tests.test_completed_tables import rows


def test_survival():
    data = rows("external_search")
    index = {(r["support"], r["input"]): r for r in data}
    assert len(data) == len(index) == 17
    for (s, arm), r in index.items():
        assert r["legal"] == r["n"] == (112 if s == "all" else 16)
        assert (
            0
            <= r["any_exact"]
            <= r["complete2"]
            <= r["panel2"]
            <= r["edges2"]
            <= r["panel1"]
            <= r["edges1"]
            <= r["n"]
        )
        assert 0 <= r["beats"] <= r["completed"] <= r["n"]
        assert 0 <= r["stop_first"] <= r["stop_top8"] <= r["n"]
        assert r["complete2"] <= r["completed"]
        if s == "all" and arm != "internal":
            for k in list(r)[2:15]:
                assert (
                    sum(
                        t[k]
                        for (group, b), t in index.items()
                        if group != "all" and arm == b
                    )
                    == r[k]
                )
            cap = rows("external_" + arm + "_capacity")[0]
            assert cap["beam_exact"] == r["any_exact"]


def test_inventory():
    data = rows("external_inventory")
    idx = {(r["support"], r["order"]): r for r in data}
    assert len(idx) == len(data) == 18
    for (s, arm), r in idx.items():
        assert r["train"] == 10000
        assert r["n"] == (112 if s in ("internal", "external") else 16)
        assert 0 <= r["attached"] <= r["second"] <= r["first"] <= r["n"]
        assert r["every"] <= r["first"] <= r["singles"] <= r["panels"]
        assert r["every_edge"] <= r["attached"] <= r["edges"] <= r["contacts"]
        for k in list(r)[3:]:
            assert idx[s, "native"][k] <= idx[s, "reordered"][k]
            if s == "external":
                assert (
                    sum(
                        q[k]
                        for (group, b), q in idx.items()
                        if b == arm and group not in ("external", "internal")
                    )
                    == r[k]
                )
