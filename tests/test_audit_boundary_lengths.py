import numpy as np
from audit_boundary_lengths import (
    METHODS,
    STAGES,
    errors,
    failed,
    length,
    metric,
    summarize,
)


def test_written_precision_and_directed_length():
    xy = metric([[0.004, 0.0], [3.004, 4.001]])
    assert length(xy) == 5
    a, b = ("x", 0), ("y", 0)
    values = errors(
        {a: 150, b: 100},
        [["gather", a, b, 1.5], ["ease", a, b, 0.5], ["seam_equal", a, b]],
    )
    assert np.allclose(values, [0, 0, 50])
    assert failed([2.99, 3.0, 3.000001]) == {2}


def test_summary_counts_lost_pass_and_keeps_failures():
    v = {k: [2.99, 4.0] for k in STAGES}
    v["mesh25"] = [3.1, 2.9]
    r = {
        "rank": 1,
        "unseen": 0,
        "labels": ["mode", "ordinary"],
        "errors": dict.fromkeys(METHODS, v),
        "verified": dict.fromkeys(METHODS, 0),
    }
    s = summarize([r, {"rank": 2, "unseen": 1, "errors": {}}])
    a = next(x for x in s if x["stage"] == "mesh25")
    assert a["n"] == 2 and a["valid"] == 1
    assert a["harmed"] == a["fixed"] == a["gather_harmed"] == a["near"] == 1
