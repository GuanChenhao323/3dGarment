from itertools import permutations

from experiments.structure.plot_free_competition import ROOT, distance, figure
from experiments.structure.sewn_verification import FAILS
from tests.test_boundary_beam_reports import read


def test_assignment_example():
    truth = [(0, 45), (45, 100)]
    for spans, winner in (
        ([(0, 80), (80, 100)], (80, 100)),
        ([(0, 40), (40, 80), (80, 100)], (40, 80)),
    ):
        costs = sorted(
            (sum(distance(*a, *b) for a, b in zip(v, truth, strict=True)), v)
            for v in permutations(spans, 2)
        )
        assert costs[0][0] < costs[1][0] and costs[0][1][1] == winner
    assert (ROOT / "paper" / "free_competition.svg").read_bytes() == figure().encode()


def test_outcomes():
    changes = read("sewn_verification")
    idx = {(r["method"], r["subset"], r["metric"]): r for r in changes}
    assert len(idx) == len(changes) == 175
    before = {r["method"]: r for r in read("paired8_lookup_scores")}
    for (m, t, f), r in idx.items():
        assert int(r["gain"]) - int(r["loss"]) == int(r["left"]) - int(r["right"])
        if t == "all":
            assert int(r["n"]) == 500 and r["right"] == before[m][f]
        if t == "unseen":
            assert int(r["n"]) == 111
        if t == "new":
            assert r["n"] == idx[m, "all", "complete"]["gain"]
            assert int(r["right"]) == 0
    failures = read("sewn_failures")
    assert len(failures) == 70
    for row in failures:
        assert sum(int(row[f]) for f in FAILS) == int(row["n"])
        k = "left" if row["matching"] == "sewn" else "right"
        assert row["verified"] == idx[row["method"], row["subset"], "verified"][k]
    pairs = read("sewn_contrasts")
    assert len(pairs) == 12
    for row in pairs:
        k = "left" if row["matching"] == "sewn" else "right"
        for x, m in (("left", "program_emitted"), ("right", row["control"])):
            assert row[x] == idx[m, "all", row["metric"]][k]
        assert int(row["gain"]) - int(row["loss"]) == int(row["left"]) - int(
            row["right"]
        )
