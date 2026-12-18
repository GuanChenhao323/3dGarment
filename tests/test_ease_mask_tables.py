import csv
from pathlib import Path


def read(name, *keys):
    with Path(f"reports/ease_{name}.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    data = {
        tuple(r[k] for k in keys): {k: int(v) for k, v in r.items() if k not in keys}
        for r in rows
    }
    assert len(rows) == len(data)
    return data


def test_endpoints_and_exhaustion():
    base = read("endpoint_scores", "arm", "policy")
    counts = read("mask_search", "arm")
    scores = read("mask_ceiling", "arm", "metric")
    assert len(counts) == 3 and len(scores) == 12
    assert sum(r["probes"] for r in counts.values()) == 16956
    for (arm,), r in counts.items():
        a, b = base[arm, "interval"], base[arm, "endpoint"]
        assert a["complete"] == r["complete"] == b["complete"]
        assert r["complete"] >= r["multi"] >= r["searched"] > 0
        assert (
            2 * r["searched"]
            <= r["probes"]
            <= r["searched"] * ((1 << r["max_ease"]) - 2)
        )
        assert r["probes"] == sum(
            r[k]
            for k in (
                "solver_failed",
                "same",
                "directed",
                "amount",
                "own",
                "miss",
                "witness",
            )
        )
        assert r["solver_failed"] == r["witness"] == 0
        for k in ("verified", "joint", "fixed_verified", "fixed_joint"):
            x = scores[arm, k]
            assert x["n"] == a["n"] == b["n"] == 500
            assert x["off"] == a[k] and x["on"] == b[k]
            assert (
                max(a[k], b[k])
                <= x["either"]
                == x["ceiling"]
                <= min(r["complete"], a[k] + b[k])
            )
            assert x["new"] == 0 and x["above_off"] == x["ceiling"] - a[k]
            if arm == "program_emitted":
                assert x["above_off"] == 0
