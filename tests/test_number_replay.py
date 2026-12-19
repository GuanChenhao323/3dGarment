from number_witness import pick

from tests.test_plan_evidence_tables import read


def test_different_tests_same_candidate():
    req = ("gather", None, 1.2, 100)
    assert pick([1.23], 1.23, req, 116.5, 100) == (True, None)
    assert pick([1.2], 1.2, req, 116.5, 100) == (True, 1.2)
    assert pick([1.25], 1.25, req, 125, 100) == (False, None)
    assert pick([1.2, 1.21], 1.22, req, 120, 100) == (True, 1.21)


def test_number_opportunities():
    rows = read("number_witness")
    assert len(rows) == 8
    pairs = read("fixed_reader_changes")
    for r in rows:
        assert r["n"] == 500
        control, t = (
            ("model", "numbers") if r["subset"] == "model" else ("roles", "all")
        )
        (p,) = [
            x
            for x in pairs
            if (r["drawing"], control, t) == (x["drawing"], x["control"], x["given"])
        ]
        assert r["eligible"] == p["gain"]
        assert r["eligible"] == sum(
            r[k] for k in ("unchanged", "ease_only", "gather_only", "mixed")
        )
        assert r["eligible"] >= r["instruction"] >= r["supported"] >= r["joint"]
        assert r["multiple"] <= r["eligible"] - r["unchanged"]
        if r["menu"] == "pool":
            (other,) = [
                x
                for x in rows
                if x["drawing"] == r["drawing"]
                and x["subset"] == r["subset"]
                and x["menu"] == "four"
            ]
            assert r["supported"] >= other["supported"]


def test_number_replay_paths():
    rows = read("number_replay")
    w = {
        (r["drawing"], r["subset"]): r
        for r in read("number_witness")
        if r["menu"] == "pool"
    }
    assert len(rows) == 12
    for key, p in w.items():
        d = {r["method"]: r for r in rows if (r["drawing"], r["subset"]) == key}
        assert d["retain"]["joint"] == p["joint"]
        for k, base in (
            ("retain", "retain"),
            ("replace", "retain"),
            ("reset", "replace"),
        ):
            r = d[k]
            assert (
                sum(r[t] for t in ("own", "residual", "t2", "cut", "rematch", "joint"))
                == p["supported"]
                == r["supported"]
            )
            assert r["gain"] - r["loss"] == r["joint"] - d[base]["joint"]
            assert r["gain"] + r["loss"] <= r["changed"]
            assert r["over_two"] <= d[base]["over_two"]
            assert r["recovered"] <= r["supported"] - p["joint"]
        if key[1] == "model":
            assert d["replace"]["recovered"] * 2 > p["supported"] - p["joint"]
