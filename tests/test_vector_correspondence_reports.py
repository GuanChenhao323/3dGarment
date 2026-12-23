from tests.test_boundary_beam_reports import read


def test_two_independent_failure_axes():
    counts = {s["subset"]: s for s in read("vector_correspondence")}
    records = read("vector_first_loss")
    for k, v in counts.items():
        seq = [r for r in records if r["subset"] == k]

        def n(f, seq=seq):
            return sum(int(r["n"]) for r in seq if f(r))

        assert n(lambda r: True) == int(v["n"])
        assert n(lambda r: r["first_loss"] == "none") == int(v["exact"])
        assert n(lambda r: r["assignment"] == "complete") == int(v["complete"])
        assert n(
            lambda r: r["assignment"] != "complete" and r["first_loss"] == "none"
        ) == int(v["exact_incomplete"])
        assert n(
            lambda r: (
                r["assignment"] != "complete"
                and r["first_loss"] in ("collapsed", "exact", "none")
            )
        ) == int(v["oriented_incomplete"])
        for f in ("verified", "joint"):
            assert sum(int(r[f]) for r in seq) == int(v[f])
            assert all(int(r[f]) == 0 for r in seq if r["assignment"] != "complete")
    for v in read("generator_room"):
        if v["subset"] == "all":
            z = counts[v["alternative"]]
            assert int(z["n"]) == int(v["extra"])
            assert int(z["n"]) - int(z["complete"]) == int(v["incomplete"])
    assert int(counts["legacy"]["n"]) == 34 and int(counts["novel"]["n"]) == 42
