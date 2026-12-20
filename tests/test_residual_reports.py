from experiments.structure.plot_edit_pool import ROOT, figure
from tests.test_plan_evidence_tables import read


def test_pools_and_selection():
    cols = ("both", "incidence", "oriented", "exact", "kind", "direction", "full")
    pools = {(r["support"], r["pool"]): r for r in read("residual_pools")}
    original = {(r["support"], r["method"]): r for r in read("residual_counts")}
    assert len(pools) == 6 and len(original) == 18
    for tag in ("all", "unseen", "novel"):
        a, b = pools[tag, "one"], pools[tag, "two"]
        assert a["plans"] <= b["plans"]
        for k in cols:
            assert original[tag, "typed"][k] <= a[k] <= b[k]
            assert original[tag, "single"][k] <= a[k]
    for prefix, primary in (("residual", "joint"), ("editchoice", "fullscore")):
        table = {(r["support"], r["method"]): r for r in read(prefix + "_counts")}
        for (tag, m), r in table.items():
            assert r["n"] == r["valid"] >= r["changed"] >= r["double"]
            assert (
                r["full"]
                <= r["direction"]
                <= r["kind"]
                <= r["oriented"]
                <= r["incidence"]
                <= r["both"]
            )
            for k in cols:
                assert r[k] <= pools[tag, "two"][k]
                if m in ("typed", "joint"):
                    assert r[k] == original[tag, m][k]
            if prefix == "editchoice":
                assert r["available"] == pools[tag, "two"]["incidence"] >= r["mixed"]
        for row in read(prefix + "_pairs"):
            s, k = row["support"], row["metric"]
            a = table[s, primary]
            b = table[s, row["baseline"]]
            assert row["gain"] - row["loss"] == a[k] - b[k]
            assert row["delta_ppm"] == round((a[k] - b[k]) * 1e6 / a["n"])
    assert (ROOT / "paper" / "edit_pool.svg").read_text(encoding="utf8") == figure()


def test_graph_failures_and_recovery():
    scores = {(r["support"], r["method"]): r for r in read("residual_counts")}
    for z in read("residual_tests"):
        assert (
            sum(z[k] for k in ("all_correct", "absent", "better", "worse", "tied"))
            == z["n"]
        )
        s = z["support"]
        if z["source"] == "all":
            assert (
                z["better"] + z["all_correct"]
                <= scores[s, z["score"]]["incidence"]
                <= z["better"] + z["all_correct"] + z["tied"]
            )
        elif s == "novel":
            assert z["n"] == 37 and z["absent"] == 23
            if z["score"] == "white":
                assert z["reference_better"] == 17
            if z["score"] == "joint":
                assert z["worse"] == 14
    assert read("residual_gate") == [{"repeat": 0, "metric_screen": 0}]
    assert read("editchoice_gate") == [{"repeat": 0}]
    r = read("editchoice_train")[0]
    assert (r["n"], r["proposals"], r["mixed"], r["available"]) == (
        2000,
        767897,
        1747,
        1752,
    )


def test_supplement_matches_reports():
    doc = (ROOT / "docs" / "visual-residual-results.md").read_text(encoding="utf8")
    lines = [r.split("|")[2:-1] for r in doc.splitlines() if r.startswith("| ")]
    fixed = {(r["support"], r["method"]): r for r in read("residual_counts")}
    learned = {(r["support"], r["method"]): r for r in read("editchoice_counts")}
    keys = ("changed", "double", "incidence", "oriented", "direction", "full")
    for lineset, bank, methods in (
        (lines[1:7], fixed, ("typed", "raw", "white", "single", "joint", "shift")),
        (lines[15:], learned, ("planner", "fullscore", "shuffle")),
    ):
        for row, m in zip(lineset, methods, strict=True):
            assert list(map(int, row)) == [bank["all", m][k] for k in keys] + [
                bank["novel", m]["incidence"]
            ]
    for row, r in zip(lines[8:14], read("residual_pools"), strict=True):
        assert [int(x.replace(",", "")) for x in row[1:]] == [
            r[k]
            for k in (
                "plans",
                "both",
                "incidence",
                "oriented",
                "exact",
                "direction",
                "full",
            )
        ]
