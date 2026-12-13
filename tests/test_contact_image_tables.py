"""Validate denominators and paired moves from released counts."""

from tests.test_completed_tables import rows


def table(name, *keys):
    data = rows("contact_" + name)
    idx = {tuple(r[k] for k in keys): r for r in data}
    assert len(idx) == len(data)
    return idx


def test_proposals():
    seq = table("proposals", "support", "input", "method", "budget")
    assert len(seq) == 204
    before = {(r["support"], r["order"]): r for r in rows("external_inventory")}
    for (s, a, m, k), v in seq.items():
        g = s if s != "all" else ("internal" if a == "internal" else "external")
        prior = before[g, "reordered"]
        assert v["n"] == prior["n"] and v["contacts"] == prior["contacts"]
        assert v["possible"] == prior["attached"] and v["available"] == prior["edges"]
        assert 0 <= v["all_types"] <= v["hit"] <= v["possible"] <= v["n"]
        assert v["hit"] <= v["unique"] <= v["supported"] <= v["types"] <= v["contacts"]
        assert v["unique"] <= v["instances"] <= v["available"]
        for metric in ("hit", "unique", "all_types", "instances"):
            assert (
                seq[s, a, m, 1][metric]
                <= seq[s, a, m, 8][metric]
                <= seq[s, a, m, 64][metric]
            )
    moves = table("proposal_moves", "support", "input", "control", "budget", "metric")
    assert len(moves) == 306
    for (s, a, other, b, k), v in moves.items():
        assert v["gain"] + v["loss"] + v["tie"] == v["n"]
        assert seq[s, a, "image", b][k] - seq[s, a, other, b][k] == v["total"]


def test_rotations():
    base = table("proposals", "support", "input", "method", "budget")
    data = table("continuation_shifts", "support", "method", "rotation")
    assert len(data) == 20
    for (a, m, t), r in data.items():
        assert r["actual"] == base["all", a, m, 8]["unique"]
        assert r["shifts"] == (96 if t == "cross" else 111)
        assert r["lo"] * r["shifts"] <= r["sum_shift"] <= r["hi"] * r["shifts"]
        if r["lo"] >= r["actual"]:
            assert r["at_least"] == r["shifts"]
        if r["hi"] < r["actual"]:
            assert r["at_least"] == 0


def test_contact_continuations():
    base = table("proposals", "support", "input", "method", "budget")
    scores = table("continuation_scores", "support", "input", "method", "selection")
    pools = table("continuation_pools", "support", "input", "method")
    assert len(pools) == 85 and len(scores) == 221
    for (s, a, m), v in pools.items():
        if m != "beam":
            assert v["seeds"] == base[s, a, m, 8]["unique"]
            assert v["has_seed"] == base[s, a, m, 8]["hit"]
        assert v["kept"] <= v["has_seed"] <= v["seeds"] <= 8 * v["n"]
        assert v["kept"] <= v["retained"] <= min(v["seeds"], v["filled"])
        assert v["kept"] <= v["any_local"] <= v["ok"] <= v["n"]
        for k in ("panels", "pairs"):
            assert v["any_exact"] <= v["any_" + k] <= v["ok"]
    for (s, a, m, k), r in scores.items():
        v = pools[s, a, m]
        assert 0 <= r["exact"] <= v["any_exact"] <= r["valid"] == v["ok"]
        assert r["local"] <= v["any_local"] and r["shared"] >= r["local"]
        for z in ("panels", "pairs"):
            assert r["exact"] <= r[z] <= v["any_" + z]
    moves = table(
        "continuation_moves", "support", "input", "control", "selection", "metric"
    )
    assert len(moves) == 408
    for (s, a, m, k, metric), r in moves.items():
        assert r["gain"] + r["loss"] + r["tie"] == r["n"]
        d = (
            scores[s, a, "image", k][metric]
            - scores[s, a, m, "mean" if m == "beam" else k][metric]
        )
        if metric == "exact":
            assert d == r["total"] == r["gain"] - r["loss"]
        else:
            assert abs(d * r["n"] - r["total"]) <= r["n"]
