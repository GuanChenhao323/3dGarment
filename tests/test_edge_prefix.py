from experiments.assembly.edge_prefix import status, tables


def test_delay_threshold():
    assert [status(n, 0.1) for n in (-1, 0, 1, 9, 10, 11)] == [
        "earlier",
        "same",
        "short",
        "short",
        "meaningful",
        "meaningful",
    ]
    assert status(10, 0.10001) == "gap"


def test_final_frame_and_early_failure():
    def path(first, n):
        return {
            "first": first,
            "frames": [{"gap": 0.0, "n": n}],
            "failure": {},
            "events": [],
        }

    cases = [
        {"base": path(20, 0), "restore": path(40, 0), "project": path(400, 0)}
        for _ in range(6)
    ]
    cases[-1]["project"] = path(19, 0)
    cases[-1]["restore"] = path(40, 1)
    a, b, c = tables(cases)["edge_prefix.csv"]
    assert a["same"] == 6 and b["meaningful"] == 6 and c["censored"] == 5
    assert b["eligible"] == c["eligible"] == 0
    cases[-1]["restore"] = path(40, 0)
    assert tables(cases)["edge_prefix.csv"][1]["eligible"] == 1
