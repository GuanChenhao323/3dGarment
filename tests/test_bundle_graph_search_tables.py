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
