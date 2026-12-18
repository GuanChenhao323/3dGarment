import csv
from pathlib import Path

import numpy as np
import pytest
from raw_request_controls import N, cycles, decision, summarize


def test_rotation_groups():
    k = "key"
    a, b = cycles({(1, k): (5, None), (5, k): (7, None), (7, k): (1, None)})
    assert b == [3] and a[5, k] == (0, 1, [1, 5, 7])
    with pytest.raises(ValueError):
        cycles({(1, k): (1, None)})


def test_no_own_leak():
    r = {
        "complete": 1,
        "missing": [{"group": 0, "hits": [1, 0, 0], "constant": 0, "plain": 0}],
    }
    c, w = summarize(r, [np.ones(N, dtype=int)])
    assert c["selected"] == c["aligned"] == c["unique"] == 1 and not w.any()
    r["missing"][0]["plain"] = 1
    c, w = summarize(r, [np.ones(N, dtype=int)])
    assert c["base"] == 1 and not c["unique"] and w.all()
    r["missing"][0].update(plain=0, hits=[])
    c, w = summarize(r, [])
    assert not c["aligned"] and not w.any()


def test_histogram():
    def read(k):
        with Path(f"reports/raw_request_{k}.csv").open(newline="") as f:
            return [
                {k: int(v) if k != "scope" else v for k, v in row.items()}
                for row in csv.DictReader(f)
            ]

    for z in read("controls"):
        hist = read("rotations")
        y = [
            z["base"] + x["additional"]
            for x in hist
            if x["scope"] == z["scope"]
            for _ in range(x["count"])
        ]
        assert len(y) == z["draws"] == 9999
        assert z["mean_milli"] == round(1000 * sum(y) / len(y))
        assert z["low"] == y[249] and z["high"] == y[9749]
        assert z["exceed"] == sum(i >= z["aligned"] for i in y)
        assert z["aligned"] - z["constant"] == z["gain_constant"] - z["loss_constant"]
        assert z["base"] <= min(y) <= max(y) <= z["substitute"]
        if z["scope"] == "all":
            assert (
                z["n"],
                z["complete"],
                z["either"],
                z["previous"],
                z["previous_shift"],
            ) == (500, 126, 71, 76, 73)
            assert decision(z, z["high"]) == z["advance"]
        else:
            assert z["n"] == z["aligned"] == 3 and z["base"] == 0
