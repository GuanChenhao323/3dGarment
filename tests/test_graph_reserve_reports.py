"""Check the anonymous proposal comparison against S90 and all nested counts."""

from tests.test_boundary_beam_reports import read
from tests.test_ring_credit_reports import cells


def test_reserve_tables():
    data = cells("graph_reserve")
    old = cells("regional_panels")
    pools = {r["subset"]: r for r in read("graph_reserve_pool")}
    assert len(data) == 15 and len(pools) == 3
    for (tag, m), row in data.items():
        ref = old[tag, "global"]
        pool = pools[tag]
        if m == "cyclic":
            assert all(row[k] == v for k, v in ref.items() if k != "method")
        if m != "shift":
            assert all(row[k] == v for k, v in ref.items() if k.startswith("first_"))
        assert (
            int(row["two_foreign"])
            <= int(row["any_foreign"])
            <= int(row["foreign"])
            <= int(row["distinct"])
            <= int(row["returned"])
            <= 4 * int(row["n"])
        )
        if m in ("reserve", "anonymous", "shift"):
            assert row["distinct"] == row["returned"]
        if m in ("named", "anonymous", "reserve"):
            assert int(row["four_graph"]) <= int(pool["pool_hit"])
        if m == "named":
            assert row["four_graph"] == pool["rank_1_4"]
        assert int(pool["pool_hit"]) == sum(
            int(pool[k]) for k in ("rank_1_4", "rank_5_8", "rank_9_16", "rank_17_32")
        )
        for metric in ("graph", "exact", "direction", "amount"):
            assert (
                int(row["first_" + metric])
                <= int(row["four_" + metric])
                <= int(row["n"])
            )
    pairs = read("graph_reserve_pairs")
    assert (
        len(pairs)
        == len({(r["subset"], r["method"], r["control"], r["metric"]) for r in pairs})
        == 180
    )
    for r in pairs:
        a, b = [data[r["subset"], r[k]] for k in ("method", "control")]
        assert int(a[r["metric"]]) - int(b[r["metric"]]) == int(r["gain"]) - int(
            r["loss"]
        )

    def hits(m):
        return int(data["novel", m]["four_graph"])

    def passed(m):
        return (
            hits(m) >= max(hits("cyclic") + 3, hits("named") + 1)
            and data["all", m]["cap"] == "0"
            and all(
                int(data["all", m][k]) + 5 >= int(data["all", "cyclic"][k])
                for k in ("four_graph", "four_exact")
            )
        )

    reserve = passed("reserve") and hits("reserve") > max(
        hits("anonymous"), hits("shift")
    )
    assert read("graph_reserve_gate") == [
        {
            "reserve": str(int(reserve)),
            "anonymous": str(int(passed("anonymous"))),
            "proposal_gap": str(int(int(pools["novel"]["pool_hit"]) < 21)),
        }
    ]


def test_graph_reserve_figure():
    from xml.etree import ElementTree

    from experiments.structure.plot_graph_reserve import ROOT, figure

    data = figure()
    assert data == (ROOT / "paper" / "graph_reserve.svg").read_text(encoding="utf8")
    svg = ElementTree.fromstring(data)
    assert len(svg.findall(".//{*}text")) >= 35
