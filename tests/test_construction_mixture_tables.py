from collections import Counter

from tests.test_degree_forest_tables import records


def test_generated_programs_and_choices():
    rows = records("construction_mixture")
    t = {(r["group"], r["arm"]): r for r in rows}
    assert len(t) == len(rows) == 27
    for old in records("profile_balance"):
        if old["arm"] == "joint":
            assert t[old["group"], "joint"] == old
    for (group, arm), r in t.items():
        assert r["n"] == {"novel": 42, "unseen": 111, "all": 500}[group]
        assert (
            r["n"] - r["failed"]
            >= min(r["panels"], r["stitches"])
            >= r["both"]
            >= r["profile"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["exact"]
            >= r["exact_full"]
            >= 0
        )
        assert r["oriented"] >= r["kind"] >= r["donor"] >= r["full"] >= r["exact_full"]
        if arm.startswith("structure"):
            assert r["full"] == r["lookup_full"]
            assert r["named"] == r["mode_named"]
    controls = records("construction_mixture_choices")
    assert len(controls) == 6
    for v in controls:
        g, k = v["group"], v["arm"]
        r = t[g, k]
        assert v["paired"] == r["n"] - r["failed"]
        assert v["paired"] >= v["choose_plus"] >= 0
        assert v["different_slots"] >= v["panel_count"] >= v["simultaneous"] >= 0
        assert v["paired"] >= v["retained_rewire"] >= v["simultaneous"]
        assert v["different_stitches"] >= v["stitch_count"]
        for m in ("both", "incidence", "oriented", "exact", "full"):
            a, b = t[g, k + "_minus"][m], t[g, k + "_plus"][m]
            assert max(a, b) <= v[m + "_either"] <= min(a + b, r["n"])
            assert v[m + "_either"] == v[m + "_missed"] + r[m]
    (decision,) = records("construction_mixture_gate")
    a = t["all", "shared"]
    b = t["novel", "shared"]
    program = int(
        a["full"] >= t["all", "independent"]["full"] + 5
        and a["full"] >= t["all", "structure"]["full"] + 3
        and a["full"] >= t["all", "joint"]["full"]
        and a["oriented"] >= 320
        and not a["failed"]
    )
    coverage = int(b["incidence"] >= 11 and b["exact"] >= 6 and a["full"] >= 115)
    assert decision == {
        "program": program,
        "coverage": coverage,
        "draw": max(program, coverage),
    }


def casualties(r):
    keys = ["both", "incidence", "oriented", "kind", "donor", "full"]
    return Counter(
        {b: r[a] - r[b] for a, b in zip(["n"] + keys[:-1], keys, strict=True)}
        | {"pass": r["full"]}
    )


def test_construction_pairs():
    rows = records("construction_mixture")
    t = {(r["group"], r["arm"]): r for r in rows}
    pairs = records("construction_mixture_pairs")
    assert (
        len({(v["group"], v["arm"], v["control"], v["metric"]) for v in pairs})
        == len(pairs)
        == 27 + 12 * (len(rows[0]) - 3)
    )
    for v in pairs:
        g, k, c, m = [v[f] for f in ("group", "arm", "control", "metric")]
        r = t[g, k]
        previous = r["lookup_full"] if c == "lookup" else t[g, c][m]
        assert r[m] - previous == v["higher"] - v["lower"]
        assert v["higher"] + v["lower"] <= r["n"]
    cells = records("construction_mixture_transitions")
    for g in ("all", "unseen", "novel"):
        for k in ("pooled", "structure", "independent", "joint"):
            block = [v for v in cells if v["group"] == g and v["control"] == k]
            for field, arm in (("before", k), ("after", "shared")):
                counts = Counter()
                for v in block:
                    counts[v[field]] += v["count"]
                assert counts == casualties(t[g, arm])
