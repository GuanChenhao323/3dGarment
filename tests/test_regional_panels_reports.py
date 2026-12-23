"""Reconcile the published scores, reference-only coverage and frozen controls."""

from tests.test_boundary_beam_reports import read
from tests.test_ring_credit_reports import cells


def test_ranked_layout_counts():
    data = cells("regional_panels")
    old = cells("ring_cross")
    assert len(data) == 21
    for key, row in data.items():
        if key in old:
            assert all(old[key][k] == v for k, v in row.items())
        for p in ("first", "four"):
            z = [
                int(row[p + "_" + m]) for m in ("graph", "exact", "direction", "amount")
            ]
            assert sorted(z, reverse=True) == z
        for k in ("graph", "exact", "direction", "amount"):
            assert (
                int(row["first_" + k])
                <= int(row["four_" + k])
                <= int(row["n"]) - int(row["empty"])
            )
    paired = read("regional_panels_pairs")
    assert (
        len(paired)
        == len({(r["subset"], r["control"], r["metric"]) for r in paired})
        == 144
    )
    for row in paired:
        a, b = [data[row["subset"], m] for m in ("group", row["control"])]
        k = row["metric"]
        assert int(row["gain"]) - int(row["loss"]) == int(a[k]) - int(b[k])


def test_union_and_decision():
    data = cells("regional_panels")
    arms = ("global", "shared", "random", "group")
    union = {r["subset"]: r for r in read("regional_panels_union")}
    for t, row in union.items():
        for k in row:
            if k.startswith(("first_", "four_")):
                values = [int(data[t, m][k]) for m in arms]
                assert max(values) <= int(row[k]) <= min(sum(values), int(row["n"]))
    novel = {m: int(data["novel", m]["first_graph"]) for m in (*arms, "shift")}
    a, b = [data["all", m] for m in ("group", "global")]
    go = (
        novel["group"] >= novel["global"] + 3
        and all(novel["group"] > novel[m] for m in ("shared", "random", "shift"))
        and int(a["first_exact"]) + 5 >= int(b["first_exact"])
        and int(a["first_amount"]) >= int(b["first_amount"])
        and all(data["all", m]["cap"] == "0" for m in novel)
    )
    upper = union["novel"]
    assert read("regional_panels_gate") == [
        {
            "advance": str(int(go)),
            "complement": str(
                int(
                    not go
                    and int(upper["first_graph"]) >= max(novel[m] for m in arms) + 3
                )
            ),
            "proposal_gap": str(int(int(upper["four_graph"]) < 21)),
        }
    ]
    fit = {r["method"]: r for r in read("regional_panels_fit")}
    assert set(fit) == set(arms)
    for r in fit.values():
        assert (
            abs(sum(int(r[k + "_ppm"]) for k in ("global", "upper", "lower")) - 1000000)
            <= 1
        )
    for m in ("group", "random"):
        assert int(fit[m][m + "_loss_ppm"]) <= int(fit["global"][m + "_loss_ppm"])
