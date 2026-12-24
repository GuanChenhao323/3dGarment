import itertools

from experiments.structure import gather_separation as s


def test_disjoint_intervals():
    for r, c, y in itertools.product(
        (1, 1.1, 1.3, 2), (1, 1.1), (1, 3, 5, 9, 63, 100, 200)
    ):
        lo = max(0, r * (y - 3), c * (y - 3))
        hi = min(r * (y + 3), c * (y + 3))
        assert s.disjoint(r, c, y) == (lo > hi + 1e-9)
    assert not s.disjoint(1.1, 1, 63)
    assert s.disjoint(1.1, 1, 63.01)


def test_partition_and_assessment():
    assert s.demand([]) == "none"
    assert s.demand([(1.1, 45)]) == "overlap"
    assert s.demand([(1.1, 90)]) == "equality_only"
    assert s.demand([(1.1, 90), (1.5, 100)]) == "separated"
    assert s.excludes([(110, 100)], 1.1) == 0
    assert s.excludes([(110, 100)], 1) == 1


def test_recovery_requires_sites_and_sides():
    a, b = ("x", 0), ("y", 1)
    x = {
        "meta": {"n_panels": 2, "n_stitches": 1},
        "panels": [{}, {}],
        "stitches": [[list(a), list(b), 1]],
    }
    m = {a: b, b: a}

    def assess(r, kind="gather"):
        return s.recovery(
            x, [r], m, {(a, b): (kind, a, 1.2 if kind == "gather" else None, 100)}
        )

    assert assess(0)["sites"] == 0
    assert assess(["gather", 0, 1.2]) == {"sites": 1, "sides": 0, "amounts": 0}
    assert assess(["gather", 1, 1.1]) == {"sites": 1, "sides": 1, "amounts": 0}
    assert assess(["gather", 1, 1.2])["amounts"] == 1
    assert assess(["gather", 1, 1.2], "seam_equal")["sites"] == 0


def test_first_loss_only():
    good = dict.fromkeys((*s.STAGES, "predicted"), 1)
    flow = s.funnel(
        [good, {**good, "located": 0, "amounts": 0}, {**good, "predicted": 0}]
    )
    assert flow["pass_all"] == flow["located_lost"] == flow["combined_lost"] == 1
    assert sum(flow.values()) == 3
