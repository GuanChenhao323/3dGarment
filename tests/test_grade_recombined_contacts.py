from collections import Counter
from itertools import permutations
from random import Random

from experiments.structure import grade_recombined_contacts as g
from tests.test_recombine_contacts import graphs


def test_anonymous_search_vs_brute_force():
    rng = Random(133)
    source = graphs()
    names, votes = g.model.fields(source)
    hits = 0
    for _ in range(160):
        nodes = list("qrst"[: rng.randint(2, 4)])
        target = (
            set(nodes),
            Counter(
                {
                    (a, b): rng.randint(1, 2)
                    for i, a in enumerate(nodes)
                    for b in nodes[i:]
                    if rng.random() < 0.23
                }
            ),
        )
        expected = any(
            g.witness(target, dict(zip(nodes, p, strict=True)), names, votes)
            for p in permutations(names, len(nodes))
        )
        actual = g.search(target, names, votes)
        assert actual["status"] == ("found" if expected else "absent")
        hits += expected
    assert 0 < hits < 160


def test_zeros_mandatory_and_unknown():
    t = set("qr"), Counter({("q", "r"): 2})
    a = {p: [(1, 1)] for p in "ab"}
    b = {("a", "b"): [(2, 1)], ("b", "b"): [(1, 1)]}
    assert g.search(t, a, b)["status"] == "absent"
    del b["b", "b"]
    assert g.search(t, a, b, limit=0)["status"] == "unknown"
    assert g.search(t, a, b)["status"] == "found"
    a["c"] = [(1, 1)]
    assert g.search(t, a, b)["status"] == "absent"
    a["c"] = [(1, 0.5), (0, 0.5)]
    assert g.search(t, a, b)["status"] == "found"


def test_capacity_and_recall():
    from tests.test_plan_evidence_tables import read

    rows = {(v["support"], v["method"]): v for v in read("recombined_graphs")}
    for a in read("spatial_contact_union"):
        if a["input"] == "spatial":
            z = rows[a["support"], "original"]
            assert all(
                a[t] == z[t]
                for t in ("n", "size", "panel_count", "simple", "graph", "roster")
            )
    cap = {(v["support"], v["method"]): v for v in read("recombined_capacity")}
    for (tag, m), z in cap.items():
        assert z["n"] == z["found"] + z["absent"] + z["unknown"]
        assert rows[tag, "original"]["graph"] <= rows[tag, m]["graph"] <= z["found"]
        assert z["gain"] == z["found"] - rows[tag, "original"]["graph"]
        assert z["truncated"] == z["unknown"] == 0
        assert cap[tag, "fixed"]["found"] <= cap[tag, "free"]["found"]
    prev = {
        v["support"]: v
        for v in read("contact_program_scores")
        if v["method"] == "coupled"
    }
    for v in read("recombined_path"):
        assert v["n"] == sum(
            v[k] for k in ("panel_error", "partner_error", "repeat_error", "incidence")
        )
        assert all(
            v[t] == prev[v["support"]][t]
            for t in (
                "n",
                "incidence",
                "oriented",
                "exact",
                "kind",
                "direction",
                "full",
                "common",
            )
        )
    for (tag, m), s in rows.items():
        assert s["graph"] - rows[tag, "original"]["graph"] == s["gain"] - s["loss"]
        assert s["named"] <= s["graph"] <= s["simple"] <= s["panel_count"] <= s["n"]
        assert s["size"] <= 64 * s["n"]
