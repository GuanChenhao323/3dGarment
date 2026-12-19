from audit_cover_instructions import summarize
from grade_within_roster import gates

from tests.test_plan_evidence_tables import read


def test_different_witnesses_for_same_design():
    d = {
        0: {"operations_sewn": 1, "mode_sewn": 0},
        1: {"operations_sewn": 0, "mode_sewn": 1},
    }
    both = summarize([0, 1, 2], d)
    assert both["plans"] == 3 and both["both_design"] == 1 and both["both_plan"] == 0
    assert not summarize([2], d)["both_design"]
    d[1]["operations_sewn"] = 1
    assert summarize([0, 1, 2], d)["both_plan"] == 1


def test_paired_scores_and_two_gates():
    scores = read("within_scores")
    diagnostics = read("within_contrasts")
    assert gates(
        {"within_scores.csv": scores, "within_contrasts.csv": diagnostics}
    ) == (False, False)
    lookup = {(r["support"], r["method"]): r for r in scores}
    for r in read("within_effects"):
        label = r["support"]
        b = lookup[label, "original"]
        a = lookup[label, r["method"]]
        k = r["metric"]
        assert a[k] - b[k] == r["gain"] - r["loss"]
        assert r["gain"] + r["loss"] <= a["changed"] <= a["valid"] == b["n"]
    ds = {(r["support"], r["method"], r["subset"]): r for r in diagnostics}
    for (g, m, s), r in ds.items():
        assert r["wins"] - ds[g, "prior", s]["wins"] == r["gain"] - r["loss"]
        assert r["selected"] <= r["wins"] <= r["errors"] - r["ties"]
        if s == "errors":
            for k in ("wins", "ties", "errors", "selected", "gain", "loss"):
                assert r[k] == ds[g, m, "listed"][k] + ds[g, m, "absent"][k]
            assert ds[g, m, "absent"]["selected"] == 0


def test_candidate_readers_and_selected_plans():
    banks = {(r["support"], r["bank"]): r for r in read("cover_instructions")}
    for r in read("within_scores"):
        q = banks[r["support"], r["method"]]
        assert q["plans"] == r["n"]
        assert all(q[k] == r[k] for k in ("incidence", "oriented", "exact"))
        assert q["operations_sewn"] == r["full"]
        assert q["both_plan"] == q["both_design"]
    for (g, b), r in banks.items():
        assert (
            r["both_plan"]
            <= r["both_design"]
            <= min(r["operations_sewn"], r["mode_sewn"])
        )
        assert r["operations_sewn"] + r["mode_sewn"] - r["both_design"] <= r["oriented"]
        for reader in ("operations", "mode"):
            assert r[reader + "_identity"] <= r[reader + "_exact"] <= r["exact"]
            assert (
                r[reader + "_identity"]
                <= r[reader + "_fixed_sewn"]
                <= r[reader + "_sewn"]
            )
            assert (
                r[reader + "_exact"]
                <= r[reader + "_sewn"]
                <= r[reader + "3"]
                <= r[reader + "2"]
                <= r["oriented"]
            )
        for k in r.keys() - {"bank", "support"}:
            assert r[k] <= banks[g, "all"][k]
            if b != "all":
                assert r[k] <= banks[g, "representatives"][k]
    for row in read("cover_vote_menus"):
        if row["branch"] == "open":
            g = row["support"]
            assert banks[g, "all"]["plans"] == row["candidates"]
            assert banks[g, "representatives"]["plans"] == row["graphs"]
            assert banks[g, "all"]["incidence"] == row["graph_support"]


def test_figure_reproduces():
    from xml.etree import ElementTree

    from plot_cover_programs import ROOT, figure

    s = figure()
    assert ElementTree.fromstring(s).tag.endswith("svg")
    assert s == (ROOT / "paper/cover_programs.svg").read_text(encoding="utf8")
