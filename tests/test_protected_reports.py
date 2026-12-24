"""Regression checks for the protected Program contrasts and clustered figure."""

from xml.etree import ElementTree

from paper.plot_protected_effects import OUT, read, render


def test_illustration():
    fig = render()
    assert OUT.read_bytes() == fig.encode()
    assert len(ElementTree.fromstring(fig).findall("{*}circle")) == 16


def test_protected_accounting():
    prior = {r["policy"]: r for r in read("exchange_roles")}
    rows = read("protect_scores")
    assert len(rows) == 6
    for row in rows:
        old = prior[row["primary"]]
        assert row["n"] == "500" and row["rejected"] == "32"
        for key in ("verified", "joint", "own", "cut"):
            assert row[key] == old[key]
        for k, a, b in (("net", "repair", "harm"), ("directed", "fixed", "broken")):
            assert int(row[k]) == int(row[a]) - int(row[b])
        if row["policy"] == "original":
            assert all(
                v == old[k]
                for k, v in row.items()
                if k not in ("policy", "changed", "primary", "veto")
            )


def test_grouped_means():
    parent = {(r["a"], r["b"], r["metric"]): r for r in read("protect_pairs")}
    groups = read("protection_groups")
    assert len(groups) == 42
    for r in groups:
        z = parent[r["a"], r["b"], r["metric"]]
        assert (r["gains"], r["losses"], r["delta_ppm"]) == (
            z["up"],
            z["down"],
            z["diff_millionths"],
        )
        assert r["groups"] == {"contour": "325", "sewn": "262"}[r["grouping"]]
        assert abs(int(r["sum_micro"]) / 500 - int(r["delta_ppm"])) <= 0.501
        if r["metric"] != "saved":
            for i, j in (("leave_min", "max_gain"), ("leave_max", "min_gain")):
                assert (int(r[i]) + int(r[j])) * 1000000 == int(r["sum_micro"])
    assert read("protection_decision") == [{"transfer": "1", "whole": "0"}]
