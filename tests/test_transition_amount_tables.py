from tests.test_degree_forest_tables import records


def test_amount_support():
    rows = records("transition_amount_scores")
    values = {(r["group"], r["pool"], r["resolution"], r["reader"]): r for r in rows}
    assert len(rows) == len(values) == 72
    for row in records("transition_vocabulary"):
        g, p, m, k = (row[j] for j in ("group", "pool", "resolution", "reader"))
        v = values[g, p, m, k]
        assert (
            v["n"] == row["n"]
            and v["side"] == row["side"]
            and v["median"] == row["full"]
        )
        assert v["side"] >= v["union"] >= max(v["shared"], v["path"])
        assert min(v["shared"], v["path"]) >= v["local"] >= v["compact"] >= v["median"]
        for field in ("side", "median", "compact", "local", "path", "shared", "union"):
            assert values[g, p, m, "menu"][field] >= v[field]
            assert values[g, p, "sewn", k][field] >= values[g, p, "exact", k][field]
            assert (
                values[g, "whole", m, k][field]
                >= values[g, "height", m, k][field] + values[g, "gains", m, k][field]
            )
    pairs = records("transition_amount_pairs")
    assert len(pairs) == 24
    for q in pairs:
        key = q["group"], q["pool"], q["resolution"]
        v = values[(*key, "menu")]
        assert (
            q["recovered"]
            == v["local"] - v["median"]
            == q["predicted_sufficient"] + q["relabel_needed"]
        )
        assert v["union"] - v["local"] == sum(
            q[x] for x in ("shared_only", "path_only", "both", "mixed_only")
        )
        assert v["shared"] - v["local"] == q["shared_only"] + q["both"]
        assert v["path"] - v["local"] == q["path_only"] + q["both"]
