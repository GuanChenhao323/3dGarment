import numpy as np
from check_spatial_law import GRID, evaluate


def test_perfect():
    p = np.zeros_like(GRID)
    p[12] = 1
    a, _ = evaluate(p, 77, 1 / GRID[12])
    assert a["crps_um"] == 0 and a["window_hit"] and a["mass_ppm"] == 1000000


def test_crps_against_pairwise():
    p = np.arange(len(GRID), dtype=float)
    p /= p.sum()
    a, _ = evaluate(p, 210, 1.7)
    expected = 210 * (
        p @ np.abs(GRID - 1 / 1.7) - 0.5 * p @ np.abs(GRID[:, None] - GRID) @ p
    )
    assert a["crps_um"] == round(expected * 1000)


def test_sparse_clusters():
    from check_spatial_law import ARMS, KEYS, summarize

    q = {m: dict.fromkeys(KEYS, 0) for m in ARMS}
    rows = [{"requests": [{**q, "subset": "modal"}]}] + [
        {"requests": []} for _ in range(110)
    ]
    table = summarize(rows)
    assert all(r["cases"] == 1 and r["n"] == 111 for r in table["summary.csv"])
    assert all(r["delta"] == r["hi"] == r["lo"] == 0 for r in table["paired.csv"])
