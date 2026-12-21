from experiments.structure import evaluate_positions as single
from experiments.structure import grade_paired_positions as pairs
from experiments.structure.plot_positions import ROOT, figure
from tests.test_plan_evidence_tables import read


def test_discrete():
    saved = {}
    for name, model in (("position", single), ("paired_position", pairs)):
        counts = {(r["support"], r["method"]): r for r in read(name + "_scores")}
        assert len(counts) == 4 * len(model.METHODS)
        assert read(name + "_gate") == [model.decision(counts)]
        for (tag, m), r in counts.items():
            assert r["common"] <= r["exact"] <= r["n"]
            if model is single:
                src = counts[tag, "source"]
                assert (
                    r["full"] == src["full"]
                    and r["oriented"] == src["oriented"] >= r["exact"]
                )
                assert r["new_site"] <= r["changed"] <= r["panels"]
            else:
                assert r["outside"] <= r["divergent"] <= r["pairs"]
                assert (
                    r["different"] <= r["divergent"]
                    and r["different"] <= r["covered"] <= r["n"]
                )
                if m == "partners":
                    assert all(
                        r[k] == saved[tag, m][k] for k in ("n", "exact", "common")
                    )
        for r in read(name + "_pairs"):
            tag, k = r["support"], r["metric"]
            assert (
                counts[tag, r["method"]][k] - counts[tag, r["baseline"]][k]
                == r["gain"] - r["loss"]
            )
        if model is single:
            saved = counts
    assert (ROOT / "paper" / "free_positions.svg").read_text(
        encoding="utf8"
    ) == figure()


def test_support():
    counts = {(r["support"], r["method"]): r for r in read("position_scores")}
    reach = {
        (r["support"], r["method"], r["metric"]): r for r in read("position_support")
    }
    assert len(reach) == 32
    for (s, m, k), r in reach.items():
        q = counts[s, "roles"]
        assert r["n"] == q["n"]
        assert r["same"] == q["exact" if k == "exact" else "common"]
        assert r["same"] + r["one"] + r["multiple"] == r["available"]
        assert r["one"] + 2 * r["multiple"] <= r["edits"]
        assert r["available"] <= reach[s, "free", k]["available"]
        assert reach[s, m, "full"]["available"] <= reach[s, m, "exact"]["available"]
        if m == "free":
            assert r["available"] == q["oriented" if k == "exact" else "full"]
    for r in read("position_novelty"):
        a = counts[r["support"], r["method"]]
        assert r["common"] <= r["exact"] <= r["oriented"] <= r["outside"] <= a["n"]
        assert all(r[k] <= a[k] for k in ("exact", "oriented", "full", "common"))
