import pytest
from trace_projected_chords import stage


def test_verification_failure_order():
    before = [{"stitch": 0, "gt": 1}]
    after = [{"stitch": 0, "gt": 1}]
    tr = {
        "initial": {"correspondence": before, "bad": [0]},
        "final": {"rematch": {"correspondence": after, "bad": []}, "over": []},
    }
    score = {
        "valid": 1,
        "verified": 1,
        "matched": 1,
        "fixed": 1,
        "harmed": 0,
        "over": 0,
        "complete": 1,
        "t2": 1,
        "t1_fail": 0,
    }
    assert stage(score, tr) == "verified"
    after[0]["gt"] = 0
    with pytest.raises(ValueError):
        stage(score, tr)
    score["verified"] = 0
    assert stage(score, tr) == "rematch"
    score["t2"] = 0
    assert stage(score, tr) == "t2"
    score["t1_fail"] = 1
    assert stage(score, tr) == "cut"
    score.update(fixed=0, over=1)
    tr["final"]["over"] = [0]
    assert stage(score, tr) == "residual"
    score["complete"] = 0
    assert stage(score, tr) == "incomplete"
    assert stage({"valid": 0}, None) == "invalid"


def test_published_transitions():
    import csv
    from pathlib import Path

    def data(name):
        with Path(f"reports/{name}.csv").open(newline="") as stream:
            return [
                {
                    k: int(v) if v.removeprefix("-").isdigit() else v
                    for k, v in r.items()
                }
                for r in csv.DictReader(stream)
            ]

    from panel_chord_transfer import METHODS
    from projected_chord_tables import STATUS, N

    by = {(r["support"], r["method"]): r for r in data("projected_chord_scores")}
    motions = {(r["support"], r["method"]): r for r in data("projected_chord_motion")}
    assert set(by) == set(motions) == {(k, m) for k in N for m in METHODS}
    for (tag, m), z in by.items():
        move = motions[tag, m]
        assert move["valid"] == z["valid"] == N[tag] - sum(z[k] for k in STATUS)
        assert (
            0
            <= z["joint"]
            <= z["verified"]
            <= z["strict"]
            <= z["complete"]
            <= z["valid"]
            <= z["n"]
            == N[tag]
        )
        assert z["joint"] <= min(z["full_rule"], z["self_pass"])
        assert move["max_solve_um"] <= 10000
        assert move["max_end_um"] <= move["max_start_um"] + move["max_solve_um"] + 1
    prev = {
        r["support"]: r for r in data("single_draft_scores") if r["method"] == "program"
    }
    for tag, v in prev.items():
        assert all(v[k] == x for k, x in by[tag, "original"].items() if k != "method")
    tr = {
        (r["method"], r["subset"], r["transition"]): r
        for r in data("projected_chord_traces")
    }
    assert len(tr) == 48
    for m in METHODS[1:]:
        for tag, n in (
            ("all", 500),
            ("spread", 203),
            ("direct_only", 113),
            ("duplicate", 47),
        ):
            sub = [tr[m, tag, t] for t in ("gain", "loss", "stay", "miss")]
            assert sum(r["n"] for r in sub) == n
            for r in sub:
                assert r["n"] == sum(
                    r[x]
                    for x in (
                        "invalid",
                        "incomplete",
                        "residual",
                        "cut",
                        "t2",
                        "rematch",
                        "verified",
                    )
                )
            if tag == "all":
                a, b = by[tag, m], by[tag, "original"]
                assert a["verified"] == sub[0]["n"] + sub[2]["n"]
                assert b["verified"] == sub[1]["n"] + sub[2]["n"]
                for metric, name, sign in [
                    ("complete", "complete", 1),
                    ("joint", "joint", 1),
                    ("t1_fail", "cut", -1),
                ]:
                    assert a[metric] - b[metric] == sign * sum(
                        r[name + "_gain"] - r[name + "_loss"] for r in sub
                    )
    for k in ("gain", "loss", "stay", "miss"):
        a, b = [tr[m, "duplicate", k] for m in ("aligned", "shift")]
        assert all(a[x] == b[x] for x in a if x != "method")
    pairs = data("projected_chord_pairs")
    assert len(pairs) == 24
    for r in pairs:
        a, b = by["all", "aligned"], by["all", r["control"]]
        key = r["metric"]
        if key.endswith("_ppm"):
            assert abs(a[key] - b[key] - r["ppm"]) <= 1
        else:
            assert (
                r["ppm"]
                == 2000 * (a[key] - b[key])
                == 2000 * (r["higher"] - r["lower"])
            )

    address = data("projected_chord_addresses")
    assert len(address) == 6
    for z in address:
        m = z["method"]
        event = z["event"]
        assert sum(z[k] for k in ("panel", "edge", "limited", "tied")) == z["n"]
        assert z["n"] == sum(
            tr[m, "all", t]["complete_" + event]
            for t in ("gain", "loss", "stay", "miss")
        )
        assert z["verified"] == tr[m, "all", event]["n"]
        assert z["verified_residual"] <= z["verified"] <= z["complete_clean"]
        assert (
            z["bad_complete"] - z["bad_incomplete"]
            == z["only_complete"] - z["only_incomplete"]
        )
