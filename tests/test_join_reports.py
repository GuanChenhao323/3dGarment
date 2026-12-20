from experiments.structure.evaluate_join_counts import decision
from experiments.structure.plot_join_counts import ROOT, figure
from tests.test_plan_evidence_tables import read


def test_blind_runs():
    a = {(v["support"], v["method"]): v for v in read("join_counts")}
    d = {(v["support"], v["method"]): v for v in read("join_detail")}
    l = {v["support"]: v for v in read("join_local")}
    assert len(a) == len(d) == 24
    assert [decision(a)] == read("join_gate")
    for (tag, m), v in a.items():
        x = d[tag, m]
        assert x["n"] == v["n"] == x["rejected"] + v["valid"]
        assert x["shared"] + x["miss"] == l[tag]["pairs"]
        assert x["wrong"] <= x["shared"]
        assert x["named_graph"] <= v["incidence"] <= v["both"] <= v["valid"]
        assert v["exact"] <= v["oriented"] <= v["incidence"]
        assert v["full"] <= v["direction"] <= v["kind"] <= v["oriented"]
        if m in ("predicted", "frequency", "shift"):
            assert l[tag][m + "_kept"] + l[tag][m + "_repaired"] == x["multi_hit"]
            assert (
                l[tag][m + "_kept"] + l[tag][m + "_dropped"] <= l[tag][m + "_correct"]
            )
        if m in ("frequency", "shift"):
            r = l[tag]
            assert (
                r[m + "_gain"] - r[m + "_loss"]
                == r["predicted_correct"] - r[m + "_correct"]
            )
    assert all(v["n"] == 89 for v in read("join_recovery"))
    pairs = read("join_pairs")
    assert len(pairs) == 147
    for v in pairs:
        t, m, k = v["support"], v["baseline"], v["metric"]
        assert a[t, "predicted"][k] - a[t, m][k] == v["gain"] - v["loss"]


def test_assisted_runs():
    a = {(v["support"], v["method"]): v for v in read("join_assistance")}
    assert len(a) == 21
    for (tag, m), v in a.items():
        if m in ("counts", "length", "mask", "address"):
            assert v["incidence"] == v["valid"]
        if m == "address":
            assert v["valid"] == v["exact"] == v["oriented"]
        assert (
            v["full"]
            <= v["direction"]
            <= v["kind"]
            <= v["oriented"]
            <= v["incidence"]
            <= v["valid"]
            <= v["n"]
        )
    pairs = read("join_steps")
    assert len(pairs) == 108
    for v in pairs:
        tag, k = v["support"], v["metric"]
        assert (
            v["gain"] - v["loss"] == a[tag, v["method"]][k] - a[tag, v["baseline"]][k]
        )
    assert (ROOT / "paper" / "join_counts.svg").read_text(encoding="utf8") == figure()


def test_residual_decomposition():
    r = {(v["support"], v["method"]): v for v in read("join_residuals")}
    assert len(r) == 12
    for v in read("join_operations"):
        assert (
            v["wrong_kind"] + v["wrong_side"] + v["wrong_value"] + v["full"] == v["n"]
        )
    for tag in ("all", "unseen", "novel"):
        a = r[tag, "either"]
        assert a["signed"] <= a["unsigned"] <= a["n"]
        for k in ("kind", "direction", "full"):
            assert (
                a[k]
                >= r[tag, "chosen"][k]
                >= max(r[tag, m][k] for m in ("predicted", "mode"))
            )
    for v in read("atomic_limits"):
        k = {"structure": "valid", "side": "direction"}.get(v["level"], v["level"])
        assert r[v["support"], "either"][k] == v["single"]
