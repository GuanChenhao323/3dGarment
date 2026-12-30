from itertools import product

from experiments.structure.panel_copy_limit import construct, limits, profile, rotation


def test_limits():
    for p in product(range(3), repeat=3):
        for t in product(range(3), repeat=4):
            row = limits(p, t, range(3), [])
            best = min(
                (
                    sum(abs(n - 1) for n in counts)
                    for counts in product(range(5), repeat=3)
                    if sorted(
                        k for k, n in zip(p, counts, strict=True) for _ in range(n)
                    )
                    == sorted(t)
                ),
                default=None,
            )
            assert row["matched"] == 1
            assert row["possible"] == row["shift"] == int(best is not None)
            if best is not None:
                assert row["extra"] + row["copies"] == best
    assert rotation(7, {0, 1, 3}) == rotation(7, {2, 3, 5}) != rotation(7, {0, 4, 6})


def test_loops_and_isolates():
    source = ({"a": 4}, [(("a", 0), ("a", 2), 1)])
    target = (
        {"a": 4, "b": 4, "c": 3},
        [(("a", 1), ("b", 0), 1), (("a", 3), ("b", 2), 0)],
    )
    donor = ({"a": 3}, [])
    for mode in ("oriented", "exact"):
        output, origin = construct(source, donor, target, mode)
        assert origin == {"a": [0, "a"], "b": [0, "a"], "c": [1, "a"]}
        assert profile(output, mode) == profile(target, mode)
        # Two rotations are equivalent on an alternating four-edge ring.
        assert {x for x, _, _ in output[1]} == {("a", 0), ("a", 2)}
        assert [(y, f) for _, y, f in output[1]] == [(("b", 0), 1), (("b", 2), 0)]
