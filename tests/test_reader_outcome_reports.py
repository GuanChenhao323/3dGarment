from collections import defaultdict

from paper.plot_closure_transfer import read


def test_replay_paths():
    totals = {(x["support"], x["arm"]): x for x in read("reader_totals")}
    assert len(totals) == 45
    for (support, key), line in totals.items():
        n, t, s, v, j = [
            int(line[k]) for k in ("n", "t2", "strict", "verified", "joint")
        ]
        assert 0 <= j <= v <= s <= t <= n
        if support == "all":
            for k in ("n", "t2", "strict", "verified", "joint"):
                assert int(line[k]) == sum(
                    int(r[k])
                    for (sub, a), r in totals.items()
                    if sub != "all" and a == key
                )
    whole = {(r["contrast"], r["metric"]): r for r in read("reader_contrasts")}
    grouped = defaultdict(list)
    for r in read("reader_strata"):
        grouped[r["contrast"], r["metric"]].append(r)
    assert len(whole) == 90 and grouped.keys() == whole.keys()
    for key, rows in grouped.items():
        assert len(rows) == 4
        for col in ("n", "up", "down"):
            assert sum(int(x[col]) for x in rows) == int(whole[key][col])
        assert (
            abs(
                sum(int(x["contribution_ppm"]) for x in rows)
                - int(whole[key]["delta_ppm"])
            )
            <= 2
        )
    for mode in ("full", "least"):
        for key in ("t2", "strict", "verified", "joint", "f1", "iou"):

            def delta(s, mode=mode, key=key):
                return int(whole[mode + "_" + s, key]["delta_ppm"])

            for a, b in (("EP", "PG"), ("EC", "CG")):
                assert abs(delta(a) + delta(b) - delta("EG")) <= 1
            assert abs(delta("EP") - delta("CG") - delta("interaction")) <= 1


def test_transfer_and_failure_partition():
    rows = read("transfer_protect_scores")
    assert len(rows) == 6
    for r in rows:
        assert int(r["directed"]) == int(r["fixed"]) - int(r["broken"])
        assert int(r["net"]) == int(r["repair"]) - int(r["harm"])
        assert r["n"] == "500" and r["rejected"] == "26"
    for r in read("transfer_protect_pairs"):
        if (
            r["a"].startswith("least_")
            and r["b"].endswith(r["a"].split("_")[1])
            and r["metric"] in ("verified", "joint")
        ):
            assert r["up"] == r["down"] == "0"
    failures = read("reader_failures")
    for arm, joint, lost, remaining in (
        ("program", 64, 10, 12),
        ("geometry", 63, 11, 13),
    ):
        for scope, n in (("all", 500 - joint), ("lost", lost)):
            sub = [r for r in failures if r["arm"] == arm and r["scope"] == scope]
            assert len(sub) == 7 and sum(int(r["n"]) for r in sub) == n
            assert all(
                0 <= int(r[k]) <= int(r["n"])
                for r in sub
                for k in ("alternate", "other")
            )
            if scope == "all":
                assert (
                    sum(int(r["n"]) for r in sub if r["stage"] in ("rules", "own"))
                    == remaining
                )
            if arm == "program":
                assert sum(int(r["alternate"]) for r in sub) == 0
