"""Reconstruct paired changes and search bounds from aggregate files."""

from tests.test_completed_tables import rows
from tests.test_contact_guidance_tables import index


def paired(name, table, size):
    data = rows(name)
    assert len(data) == size
    keys = set()
    for r in data:
        tag, a, b, k = (r[x] for x in ("support", "method", "control", "metric"))
        keys.add((tag, a, b, k))
        n = r["n"]
        assert n == table[tag, a]["n"] == table[tag, b]["n"]
        assert r["higher"] + r["lower"] + r["tied"] == n
        delta = table[tag, a][k] - table[tag, b][k]
        assert r["higher"] - r["lower"] == delta
        assert abs(delta * 1e6 / n - r["ppm"]) <= 1
        assert 0 <= r["p_ppm"] <= 10**6
    assert len(keys) == size


def test_search_bounds():
    data = index("bundles_graph_search_scores", "support", "method")
    old = index("bundles_structure_scores", "support", "method")
    div = index("bundles_graph_search_diversity", "support", "method")
    assert len(data) == 45 and len(div) == 6
    for (tag, k), r in data.items():
        assert r["n"] == {"all": 388, "unseen": 76, "new_graph": 34}[tag]
        assert (
            r["exact"]
            <= r["oriented"]
            <= r["sewn_order"]
            <= r["incidence"]
            <= r["both"]
            <= min(r["panels"], r["stitches"])
        )
        assert r["exact"] <= r["collapsed"] <= r["incidence"]
        assert r["named_exact"] <= r["named_graph"] <= r["incidence"]
        assert r["named_exact"] <= r["exact"]
        if k == "joint":
            for key in old[tag, k].keys() & r.keys():
                assert r[key] == old[tag, k][key]
            continue
        mode = k.split("_")[0]
        d = div[tag, mode]
        assert d["n"] <= d["unique"] <= d["named"] <= d["plans"] <= d["n"] * 4
        if mode == "graphs":
            assert d["named"] == d["plans"]
        for key, v in r.items():
            if type(v) == int:
                assert v <= data[tag, mode + "_top4"][key]
                assert data[tag, "joint"][key] <= data[tag, mode + "_top2"][key]
    paired("bundles_graph_search_pairs", data, 345)


def test_frozen_drawings():
    data = index("bundles_graph_check_scores", "support", "method", "policy")
    old = index("bundles_messages_scores", "support", "method")
    plans = index("bundles_graph_search_scores", "support", "method")
    assert len(data) == 171
    for (tag, k, policy), r in data.items():
        assert r["n"] == plans[tag, "joint"]["n"]
        assert (
            r["joint"]
            <= r["verified"]
            <= r["complete"]
            <= r["counts"]
            <= r["valid"]
            <= r["n"]
        )
        assert r["joint"] <= r["full_rule"] <= r["complete"]
        assert r["exact_verified"] <= min(r["exact_complete"], r["verified"])
        assert r["exact_complete"] <= r["complete"]
        for key in ("valid", "counts", "complete", "exact_complete"):
            assert r[key] == data[tag, k, "program"][key]
        if k == "joint":
            prev = old[tag, "program_" + policy]
            for key in ("complete", "full_rule", "verified", "exact_verified", "joint"):
                assert r[key] == prev[key]
        for mode in ("graphs", "ordinary"):
            if k == "joint" or k.startswith(mode + "_"):
                for key, v in r.items():
                    if type(v) == int:
                        assert v <= data[tag, mode + "_any", policy][key]
                v = plans[tag, mode + "_top4"]
                assert r["counts"] <= v["stitches"]
                assert r["exact_complete"] <= v["exact"]
        if (tag, k) in plans:
            assert r["counts"] <= plans[tag, k]["stitches"]
            assert r["exact_complete"] <= plans[tag, k]["exact"]
    prog = {(tag, m): r for (tag, m, p), r in data.items() if p == "program"}
    paired("bundles_graph_check_pairs", prog, 216)
