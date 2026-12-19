from audit_graph_exchange import graphs
from audit_realized_graphs import differing, key, summary

from tests.test_graph_exchange import graph


def test_exact_counterpart_requires_named_multiplicity():
    a, b, c, d, e = graphs(
        [
            graph("abc", ["ab", "ab"]),
            graph("abc", ["ac", "ac"]),
            graph("abc", ["ab"]),
            graph("abcd", ["ab", "ab"]),
            graph("cba", ["ba", "ab"]),
        ]
    )
    assert a[3] == b[3] and key(a) != key(b)
    assert key(a) == key(e)
    assert [differing(a, x) for x in (b, c, d, e)] == [
        "partners",
        "multiplicity",
        "roster",
        "same",
    ]


def test_exchange_averages_per_anchor_and_keeps_unmatched():
    bad = {"kind": "multiplicity", "miss": 1, "delta": [-1, 0], "equal": 0, "peers": []}
    a = dict(bad, peers=[1, 2], actual=[[-1, 0, 2, 0, -1]] * 2, nearest=[1], overlap=0)
    b = dict(bad, peers=[3], actual=[[-1, 0, -2, 0, -1]], nearest=[0, 1], overlap=1)
    s = summary([a, b, bad, dict(bad, miss=0, kind="partners")])
    assert (s["n"], s["miss"], s["matched"], s["overlap"]) == (4, 3, 2, 1)
    assert s["swap"] == 500000 and s["nearest"] == 750000 and s["truth"] == 0
    assert s["alias_prediction"] == 1
    assert summary([bad])["swap"] == -1
