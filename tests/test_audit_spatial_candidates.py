import numpy as np
from audit_spatial_candidates import boot, scope


def test_optimistic_coverage():
    def hit(k):
        return {
            "subset": "other",
            "role": 1,
            **{
                m: {"hit": int(k == m), "error_um": 0}
                for m in ("late", "local", "common", "modal", "shift")
            },
        }

    x = {"requests": [hit("common"), hit("local")]}
    c = scope(x, "auto")[0]
    assert c["per_edge"] == 1 and c["per_design"] == 0 and c["best_one"] == 1
    x["requests"].append(hit("shift"))
    assert scope(x, "auto")[0]["per_edge"] == 0
    x["requests"][-1] = {"subset": "other", "role": 0}
    c = scope(x, "auto")[0]
    assert c["per_edge"] == 0 and c["any_hits"] == 2


def test_cluster_ratio():
    n = np.array([1, 2, 3, 4])
    ci = boot(n, np.stack([n, -n], 1))
    np.testing.assert_array_equal(ci, [[1, 1, 1], [-1, -1, -1]])
