import csv
from pathlib import Path


def records(name):
    with (
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("reports", name + ".csv")
        .open(encoding="utf8") as f
    ):
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_graph_intervention():
    t = {(r["group"], r["arm"]): r for r in records("state_intervention")}
    assert len(t) == 16
    a = {(r["group"], r["arm"]): r for r in records("command_state_scores")}
    prev = {(r["group"], r["arm"]): r for r in records("supplied_instructions")}
    for (g, k), s in t.items():
        y = prev[g, "graph_joint_operations" if k != "mode" else "graph_joint_mode"]
        assert (
            s["n"] == y["n"]
            and s["signed"] == y["selected_signed"]
            and s["available"] == y["available_donor"]
        )
        assert (
            s["signed"]
            >= s["counts"]
            >= s["kind"]
            >= s["donor"]
            >= s["scale"]
            >= s["full"]
        )
        assert s["available"] >= s["donor"]
        if k in ("emitted", "mode"):
            for m, f in [
                ("kind", "kind"),
                ("donor", "donor"),
                ("scale", "shared"),
                ("full", "median"),
            ]:
                assert s[m] == y["selected_" + f]
        if g == "novel":
            assert all(s[v] == a[g, k][v[6:]] for v in s if v.startswith("image_"))
    pairs = records("state_intervention_pairs")
    assert (
        len({(r["group"], r["arm"], r["control"], r["metric"]) for r in pairs}) == 176
    )
    for r in pairs:
        g, k, c, m = r["group"], r["arm"], r["control"], r["metric"]
        baseline = t[g, k]["image_" + m] if c == "image" else t[g, c][m]
        assert r["higher"] - r["lower"] == t[g, k][m] - baseline
