"""Reconcile independent counts, control differences and the registered decision."""

from tests.test_boundary_beam_reports import read
from tests.test_ring_credit_reports import cells


def test_capacity_subsets():
    cap = cells("bank_capacity")
    attr = cells("bank_capacity_attribution")
    assert len(cap) == len(attr) == 12
    for key, row in cap.items():
        a = {k: int(v) for k, v in attr[key].items() if k not in ("method", "subset")}
        assert int(row["unknown"]) == a["unresolved"] == 0
        assert (
            int(row["shape"])
            == a["n"] - a["no_shape"]
            == int(row["both"]) + a["outside"]
        )
        assert int(row["fixed"]) == a["reachable"]
        assert int(row["values"]) == a["reachable"] + a["amount_only"] + a["either"]
        assert int(row["medians"]) == a["reachable"] + a["role_only"] + a["either"]
        assert int(row["both"]) == int(row["values"]) + a["role_only"] + a["joint"]
    for p in read("bank_capacity_pairs"):
        r = cap[p["subset"], "union"]
        assert int(p["gain"]) - int(p["loss"]) == int(r[p["method"]]) - int(
            r[p["control"]]
        )


def test_fixed_plan_readout():
    old = cells("ring_cross")
    scores = {(r["subset"], r["plan"], r["method"]): r for r in read("partial_vote")}
    support = {(r["subset"], r["plan"]): r for r in read("partial_vote_support")}
    assert len(scores) == 36 and len(support) == 6
    for (t, p, m), row in scores.items():
        prev = old[t, p]
        info = support[t, p]
        assert row["n"] == prev["n"] == info["n"]
        assert row["exact"] == prev["first_exact"] == info["shape"]
        assert (
            int(row["amount"])
            <= int(row["direction"])
            <= int(row["kind"])
            <= int(row["exact"])
        )
        assert int(row["amount"]) <= int(info["union_amount"]) <= int(info["both"])
        if m in ("original", "numbers"):
            assert row["direction"] == prev["first_direction"] == info["direction"]
        if m == "original":
            assert row["amount"] == prev["first_amount"] == info["fixed"]
            assert row["changed"] == "0"
    pairs = read("partial_vote_pairs")
    assert (
        len(pairs)
        == len({(r["subset"], r["plan"], r["control"], r["metric"]) for r in pairs})
        == 90
    )
    for r in pairs:
        a, b = [scores[r["subset"], r["plan"], m] for m in ("joint", r["control"])]
        k = r["metric"]
        assert int(r["gain"]) - int(r["loss"]) == int(a[k]) - int(b[k])

    def count(m, k="amount", p="old_old"):
        return int(scores["all", p, m][k])

    go = (
        count("joint") >= count("original") + 5
        and count("joint", "direction") >= count("original", "direction")
        and all(
            count("joint") > count(m)
            for m in ("numbers", "shift", "marginal", "structure")
        )
        and count("joint", p="pair_pair") >= count("original", p="pair_pair")
        and all(r["cap"] == "0" for r in scores.values())
    )
    assert read("partial_vote_gate") == [{"advance": str(int(go))}]
