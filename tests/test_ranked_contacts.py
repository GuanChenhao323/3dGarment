from collections import Counter

from experiments.structure import grade_ranked_contacts as g
from tests.test_recombine_contacts import graphs


def test_graph_relabel():
    a = set("ab"), Counter({("a", "a"): 1, ("a", "b"): 2})
    graph = g.proof_graph(a, {"a": "z", "b": "x"})
    assert g.x.unpack(graph) == (set("zx"), Counter({("z", "z"): 1, ("x", "z"): 2}))


def test_combined_pool():
    sources = graphs()
    ranked = g.model.predict(sources, (set(), set()))
    old = {
        "original": sources,
        "free": {"first": None, "fresh": []},
        "fixed": {"first": None, "fresh": []},
    }
    groups = g.choices(ranked, old)
    for key in g.model.METHODS:
        assert groups[key + "_first"][0] in groups[key]
        assert groups[key][: len(sources)] == sources


def test_published_recall_and_upper_bounds():
    from tests.test_plan_evidence_tables import read

    s = {(r["support"], r["method"]): r for r in read("ranked_graphs")}
    assert len(s) == 27
    cap = {
        r["support"]: r for r in read("recombined_capacity") if r["method"] == "fixed"
    }
    for a in read("recombined_graphs"):
        k = a["support"], a["method"]
        if k in s:
            assert all(a[t] == s[k][t] for t in (*g.prior.FIELDS, "size", "n"))
    for (tag, m), a in s.items():
        fixed = s[tag, "fixed"]
        assert a["graph"] - fixed["graph"] == a["gain"] - a["loss"]
        if m in g.model.METHODS:
            assert s[tag, m + "_first"]["graph"] <= a["graph"] <= cap[tag]["found"]
            assert a["size"] == fixed["size"]
    d = {r["method"]: r for r in read("ranked_order")}
    (earlier,) = read("contact_program_ceiling")
    assert all(earlier[t] == d["original"][t] for t in earlier)
    for m in g.ARMS:
        assert d[m]["graph"] == s["novel", m]["graph"]
    for a in d.values():
        assert (
            a["common"]
            <= a["full"]
            <= a["direction"]
            <= a["kind"]
            <= a["oriented"]
            <= a["graph"]
        )
        assert a["exact"] <= a["oriented"]
    assert d["added"]["graph"] + d["original"]["graph"] == d["union"]["graph"]
    assert d["proof"]["graph"] == cap["novel"]["found"]
    gate = int(
        d["star"]["graph"] >= d["fixed"]["graph"] + 2
        and d["star"]["graph"] > max(d[m]["graph"] for m in ("degree", "balanced"))
    )
    assert read("ranked_gate") == [{"advance": gate}]
