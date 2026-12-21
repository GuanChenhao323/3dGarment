from tests.test_plan_evidence_tables import read


def test_projection_scores():
    scores = {(x["scope"], x["method"]): x for x in read("bound_role_scores")}
    reference = {(x["support"], x["method"]): x for x in read("contact_program_scores")}
    for (tag, m), v in scores.items():
        assert v["ordered"] >= v["kind"] >= v["direction"] >= v["full"] >= v["common"]
        assert v["common"] <= v["positions"] <= v["ordered"] <= v["n"]
        assert v["joint"] <= min(v["self_pass"], v["full_rule"], v["verified"])
        assert v["verified"] <= v["strict"] <= v["complete"]
        assert v["peak_um"] <= 10000
        assert (
            v["valid"]
            + sum(
                v[k]
                for k in ("solver_failed", "generation_rejected", "relation_rejected")
            )
            == v["n"]
        )
        if m in ("coupled", "local"):
            b = reference[tag, m]
            assert v["ordered"] == b["oriented"]
            for k in ("direction", "full", "kind", "common"):
                assert v[k] == b[k]
        else:
            base = scores[tag, {"fixed": "coupled", "count": "local"}[m]]
            for k in (
                "generation_rejected",
                "matched",
                "complete",
                "ordered",
                "positions",
            ):
                assert v[k] == base[k]
            assert (
                v["over"] + v["fixed"] - v["harmed"]
                == base["over"] + base["fixed"] - base["harmed"]
            )
            assert v["attached"] <= min(base["verified"], v["full_rule"])
    for v in read("bound_role_pairs"):
        a = scores[v["scope"], v["method"]]
        b = scores[v["scope"], v["control"]]
        k = v["metric"]
        if k.endswith("_ppm"):
            assert abs(v["delta_ppm"] - (a[k] - b[k])) <= 1
        else:
            assert a[k] - b[k] == v["rise"] - v["fall"]
            assert round(1e6 * (a[k] - b[k]) / a["n"]) == v["delta_ppm"]


def test_unfamiliar_followup():
    a, b = read("bound_role_novel")
    assert a["n"] == b["n"] == 2
    assert a["method"] == "local" and b["method"] == "count"
    assert a["ordered"] == b["ordered"]
    assert b["amount_errors"] >= b["direction"] - b["full"]
    assert a["amount_errors"] == -1


def test_figure_reproducible():
    from pathlib import Path
    from xml.etree import ElementTree

    from experiments.structure.plot_bound_roles import figure

    data = figure()
    assert ElementTree.fromstring(data).tag.endswith("svg")
    assert data == (
        Path(__file__).resolve().parents[1] / "paper/bound_roles.svg"
    ).read_text(encoding="utf8")
