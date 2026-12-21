from experiments.structure import grade_alternative as study
from tests.test_plan_evidence_tables import read
from tests.test_turning_reports import scores


def test_policy_needs_no_target():
    f = {"program": (0, 0), "mode": (1, 0), "equal": (0, 0)}
    d = {"program": (1, 1), "mode": (1, 1), "equal": (1, 0)}
    assert study.policy(f, d) == {"program": 1, "mode": 0, "equal": 0}


def test_only_vertices_change():
    a = {"panels": [{"verts": [1], "edges": [2]}], "stitches": [1]}
    b = {"panels": [{"verts": [7], "edges": [2]}], "stitches": [1]}
    assert study.model.same_boundary(a, b)
    assert not study.model.same_boundary(a, {**b, "stitches": [0]})
    b["panels"][0]["edges"] = [1]
    assert not study.model.same_boundary(a, b)


def test_placement_evidence():
    s, pairs = scores("placement")
    assert len(s) == 66 and len(pairs) == 858
    pool = {(x["support"], x["rule"]): x for x in read("placement_pool")}
    assert len(pool) == 18
    assert read("placement_gate") == [study.decision(s, pool)]
    for (t, k), v in pool.items():
        a, b, c = [s[t, m, k] for m in study.HEADS]
        assert a["n"] == b["n"] == c["n"] == v["n"] == study.GROUPS[t]
        assert c["self_pass"] == a["self_pass"] + c["switched"]
        assert c["joint"] >= a["joint"] and c["t1_fail"] <= a["t1_fail"]
        for w in ("verified", "complete", "joint", "exact_joint", "t2"):
            assert max(a[w], b[w], c[w]) <= v[w] <= min(v["n"], a[w] + b[w])
            x = next(
                x
                for x in pairs
                if x["support"] == t
                and x["rule"] == k
                and x["method"] == "direct"
                and x["baseline"] == "free"
                and x["metric"] == w
            )
            assert v[w] == a[w] + x["rise"] == b[w] + x["fall"]
            assert abs(c[w] - a[w]) <= c["switched"]
        if t == "unmatched":
            assert a["complete"] == 0
        if t == "miss":
            assert a["complete"] == 13 and a["t2"] == 0
