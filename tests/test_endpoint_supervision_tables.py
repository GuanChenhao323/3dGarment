from collections import Counter

from tests.test_degree_forest_tables import records


def test_progressive_assignment():
    data = records("endpoint_supervision")
    ix = {(r["group"], r["arm"]): r for r in data}
    assert len(data) == len(ix) == 12
    for r in records("boundary_energy_scores"):
        if r["arm"] == "joint" and (r["group"], "joint") in ix:
            q = ix[r["group"], "joint"]
            assert all(q[k] == v for k, v in r.items())
    for (g, k), v in ix.items():
        assert v["n"] == {"all": 500, "unseen": 111, "novel": 42}[g]
        assert (
            v["n"]
            >= v["panels"]
            >= v["capacity"]
            >= v["incidence"]
            >= v["oriented"]
            >= v["exact"]
            >= 0
        )
        assert v["capacity"] >= v["sizes"] >= v["exact"]
        assert (
            v["n"] - v["failed"]
            >= v["complete"]
            >= v["typed"]
            >= v["roles"]
            >= v["named"]
            >= 0
        )
        assert v["complete"] >= v["mode_roles"] >= v["mode_named"] >= 0
        assert (
            min(v["target"], v["pred"])
            >= v["match"]
            >= v["kind_hits"]
            >= v["side_hits"]
            >= v["hits"]
            >= 0
        )
        assert v["match"] >= v["mode_sides"] >= v["mode_hits"] >= 0
        assert v["target"] == ix[g, "joint"]["target"]
    assert ix["all", "joint"]["target"] == 14266

    def stages(v):
        return Counter(
            {
                "failed": v["failed"],
                "address": v["n"] - v["failed"] - v["complete"],
                "type": v["complete"] - v["typed"],
                "donor": v["typed"] - v["roles"],
                "amount": v["roles"] - v["named"],
                "pass": v["named"],
            }
        )

    cells = records("endpoint_supervision_steps")
    pairs = records("endpoint_supervision_pairs")
    assert len(pairs) == 270
    for v in pairs:
        g, a, b, m = [v[k] for k in ("group", "arm", "control", "metric")]
        x, y = ix[g, a], ix[g, b]
        assert x[m] - y[m] == v["higher"] - v["lower"]
        assert v["delta"] == round(1e6 * (x[m] - y[m]) / x["n"])
        assert v["higher"] + v["lower"] <= x["n"]
        if m == "roles":
            rows = [
                r for r in cells if (r["group"], r["arm"], r["control"]) == (g, a, b)
            ]
            p, q = Counter(), Counter()
            high = low = 0
            good = ("pass", "amount")
            for r in rows:
                n = r["count"]
                p[r["before"]] += n
                q[r["after"]] += n
                high += n * int(r["before"] not in good and r["after"] in good)
                low += n * int(r["after"] not in good and r["before"] in good)
            assert p == stages(y) and q == stages(x)
            assert (high, low) == (v["higher"], v["lower"])
    d, j = ix["all", "directed"], ix["all", "joint"]
    gate = {
        f"over_{k}": int(d["roles"] - ix["all", k]["roles"] >= 3)
        for k in ("kind", "occupancy")
    }
    gate["over_joint"] = int(d["roles"] > j["roles"])
    gate["retain"] = int(
        d["named"] >= j["named"] - 2
        and d["oriented"] >= j["oriented"] - 5
        and d["failed"] == 0
    )
    gate["directed_draw"] = int(all(gate.values()))
    for k in ("occupancy", "kind", "directed"):
        v, w = ix["novel", k], ix["all", k]
        gate[k + "_novel"] = int(
            v["incidence"] >= 10
            and v["oriented"] >= 8
            and v["exact"] >= 6
            and w["oriented"] >= 318
            and w["failed"] == 0
        )
    assert records("endpoint_supervision_gate") == [gate]
