from grade_port_components import FIELDS

from tests.test_plan_evidence_tables import read


def keyed(name):
    rows = read(name + "_scores")
    out = {(r["support"], r["arm"], r["method"]): r for r in rows}
    assert len(out) == len(rows)
    return out


def test_selection_preserves_frozen_candidates_and_controls():
    scores = keyed("portrank")
    candidates = keyed("portedit")
    assert len(scores) == 54 and len(candidates) == 81
    for (tag, arm, method), z in scores.items():
        n = {"all": 500, "unseen": 111, "novel": 42}[tag]
        assert z["valid"] == z["n"] == n
        assert z["ordered"] <= z["oriented"] <= z["incidence"] <= z["both"]
        base = candidates[tag, arm, "base"]
        cap = candidates[tag, arm, "pool_sum"]
        assert n <= cap["size"] <= 4 * n
        assert z["incidence"] - base["incidence"] == z["rescued"] - z["spoiled"]
        if method in ("base", "score"):
            assert all(z[f] == candidates[tag, arm, method][f] for f in FIELDS)
        if method != "score":
            assert all(z[f] <= cap[f] for f in FIELDS)
            assert (
                z["missed"]
                == cap["incidence"] - z["incidence"]
                == z["missed_count"] + z["missed_links"]
            )
        if tag == "novel":
            assert candidates[tag, arm, "pool_whole"]["incidence"] == base["incidence"]


def test_both_paired_tables_preserve_differences():
    for tag in ("portedit", "portrank"):
        scores = keyed(tag)
        rows = read(tag + "_effects")
        assert len(rows) == 180
        for row in rows:
            key = row["support"], row["arm"]
            v = scores[key + (row["method"],)]
            base = scores[key + ("base",)]
            diff = v[row["metric"]] - base[row["metric"]]
            assert diff == row["gain"] - row["loss"]
            assert abs(row["delta_ppm"] - 1e6 * diff / v["n"]) <= 0.51
