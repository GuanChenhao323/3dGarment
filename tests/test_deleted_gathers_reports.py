"""Check paired counts, unchanged controls and both decision paths."""

from tests.test_boundary_beam_reports import read


def test_deleted_gathers():
    prior = {
        (r["subset"], r["plan"]): r
        for r in read("partial_vote")
        if r["method"] == "original"
    }
    rows = read("deleted_gathers")
    data = {(r["subset"], r["plan"], r["method"]): r for r in rows}
    assert len(rows) == len(data) == 42
    for (t, p, m), r in data.items():
        original = data[t, p, "original"]
        for k in ("n", "exact", "kind", "direction"):
            assert r[k] == prior[t, p][k]
        assert original["amount"] == prior[t, p]["amount"]
        assert original["edited"] == original["changed"] == "0"
        for k in ("num", "present", "gathers", "eligible"):
            assert r[k] == original[k]
        assert (
            int(r["edited"])
            <= int(r["changed"])
            <= int(r["eligible"])
            <= int(r["gathers"])
        )
        assert int(r["hit"]) <= int(r["num"]) <= int(r["gathers"])
        assert int(r["whole"]) <= int(r["present"]) <= int(r["direction"])
        assert int(r["amount"]) <= int(r["direction"])
        assert (r["mean_mm"] == "NA") == (r["num"] == "0")
    pairs = read("deleted_gathers_pairs")
    assert (
        len(pairs)
        == len({(r["subset"], r["plan"], r["method"], r["control"]) for r in pairs})
        == 66
    )
    for r in pairs:
        a, b = [data[r["subset"], r["plan"], r[m]] for m in ("method", "control")]
        assert int(a["amount"]) - int(b["amount"]) == int(r["gain"]) - int(r["loss"])

    def hits(m, p="old_old"):
        return int(data["all", p, m]["amount"])

    def enough(m):
        return hits(m) >= max(
            hits("original") + 5, hits("shift") + 1, hits("frequency") + 1
        ) and hits(m, "pair_pair") >= hits("original", "pair_pair")

    methods = ("direct", "point", "fitted")
    go = enough("deleted") and hits("deleted") > max(map(hits, methods))
    assert read("deleted_gathers_gate") == [
        {"advance": str(int(go)), **{m: str(int(enough(m))) for m in methods}}
    ]
