import numpy as np
import pytest
from audit_assembly_crossings import counts, detect, stage, tables


def test_time():
    assert [stage(i) for i in (-1, 0, 30, 40, 50, 60, 239, None)] == [
        "initial",
        "weightless",
        "weightless",
        "ramp",
        "ramp",
        "full",
        "full",
        "never",
    ]
    with pytest.raises(ValueError):
        stage(39)


def test_actual_crossing_and_virtual_exclusion():
    v = np.array(
        [
            [0, 0, 0],
            [2, 0, 0],
            [0, 2, 0],
            [0.2, 0.2, -1],
            [0.2, 0.2, 1],
            [0.9, 0.4, 0.3],
        ]
    )
    f = np.array([[0, 1, 2], [3, 4, 5]])
    hits = detect(v, f)
    seam = np.arange(6) == 2
    panel = np.arange(6) // 3
    nodes = np.arange(6)
    t, p = counts(hits, f, nodes, panel, seam)
    assert p == {(0, 1)} and t["seam"] == t["across"] == 1 and not t["same"]
    u, _ = counts(hits, f, nodes, panel * 0, ~np.ones(6, bool))
    assert u["same"] == u["other"] == 1
    nodes[3] = nodes[0]
    assert not counts(hits, f, nodes, panel, seam)[1]
    v[3:, 2] += 2
    assert not counts(detect(v, f), f, nodes, panel, seam)[0]["raw"]


def test_gate_ignores_generated_results():
    def trial(s):
        return {
            "stage": s,
            "states": [
                {
                    "frame": 239,
                    "raw": 0,
                    "remote": 0,
                    "same": 0,
                    "across": 0,
                    "seam": 0,
                    "other": 0,
                }
            ],
            "early_final": 0,
            "start_final": 0,
        }

    cases = [
        {
            "source": trial(s),
            "emitted": trial("initial"),
            "procedure": trial("weightless"),
        }
        for s in ("ramp", "full", "ramp", "full", "initial", "weightless", "never")
    ]
    assert tables(cases)["crossstage_gate.csv"] == [
        {"placement": 0, "sewing": 0, "gravity": 1}
    ]
