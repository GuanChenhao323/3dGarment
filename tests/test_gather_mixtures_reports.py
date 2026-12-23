from tests.test_boundary_beam_reports import read


def test_combination_support_and_uniques():
    rows = read("gather_mixtures")
    data = {(r["subset"], r["plan"]): r for r in rows}
    overlap = {(r["subset"], r["plan"]): r for r in read("gather_mixtures_overlap")}
    prior = {(r["subset"], r["plan"], r["method"]): r for r in read("deleted_gathers")}
    assert len(data) == len(overlap) == len(rows) == 6
    for (t, p), r in data.items():
        orig = prior[t, p, "original"]
        v = overlap[t, p]
        assert orig["direction"] == r["direction"] and r["original"] == orig["amount"]
        assert r["direct"] == prior[t, p, "direct"]["amount"]
        assert int(r["direct"]) <= int(r["single"])
        order = [
            int(r[k])
            for k in ("original", "single", "select", "blend", "free", "direction", "n")
        ]
        assert order == sorted(order)
        assert v["total"] == orig["num"]
        assert int(v["union"]) <= int(v["total"])
        unique = 0
        for m in ("original", "frequency", "direct", "point", "fitted", "deleted"):
            assert int(v[m]) <= int(prior[t, p, m]["hit"]) <= int(v["union"])
            unique += int(v[m])
        assert unique + int(v["shared"]) == int(v["union"])
    pairs = read("gather_mixtures_pairs")
    assert (
        len(pairs)
        == len({(r["subset"], r["plan"], r["method"], r["control"]) for r in pairs})
        == 48
    )
    for r in pairs:
        a = data[r["subset"], r["plan"]]
        assert r["loss"] == "0"
        assert int(r["gain"]) == int(a[r["method"]]) - int(a[r["control"]])
    a, b = [
        {k: int(v) for k, v in data["all", p].items() if k not in ("subset", "plan")}
        for p in ("old_old", "pair_pair")
    ]
    decision = "neither"
    for m in ("select", "blend"):
        if (
            a[m] >= max((a["free"] + a["original"]) / 2, a["direct"] + 10)
            and b[m] >= b["direct"] + 10
        ):
            decision = m
            break
    assert read("gather_mixtures_gate") == [{"decision": decision}]


def test_main_text_intervention_numbers():
    from pathlib import Path

    article = (
        Path(__file__).resolve().parents[1] / "paper" / "manuscript.md"
    ).read_text(encoding="utf8")
    grades = {
        r["method"]: r
        for r in read("deleted_gathers")
        if r["subset"] == "all" and r["plan"] == "old_old"
    }
    a, b = grades["original"], grades["deleted"]
    z = next(
        r
        for r in read("gather_mixtures")
        if r["subset"] == "all" and r["plan"] == "old_old"
    )
    assert (
        f"their {a['num']} gathered seams from {float(a['mean_mm']):.2f} to {float(b['mean_mm']):.2f} mm"
        in article
    )
    assert a["whole"] == b["whole"] and a["amount"] == b["amount"]
    assert (
        f"every gather right on {b['whole']} designs and all numerical instructions right on {b['amount']} of {b['n']}"
        in article
    )
    assert f"only {z['select']} complete programs" in article
    assert f"ceiling to {z['blend']}, compared with {z['free']}" in article
    assert f"Thus {int(z['free']) - int(z['blend'])} designs required" in article
