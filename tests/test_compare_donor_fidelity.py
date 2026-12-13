from compare_donor_fidelity import addresses, summarize

from tests.test_free_boundary_lengths import sample


def test_preserve_edge_order():
    p, _ = sample()
    d = addresses(
        p,
        {
            "correspondence": [
                {"source": "gt_match", "stitch": 0, "gt": [["z", 1], ["y", 1]]},
                {"source": "unmatched", "stitch": 1},
            ]
        },
    )
    assert d == {("a", 0): ("z", 1), ("b", 0): ("y", 1)}


def test_count_weighted():
    def one(x):
        return {"error": [[x, -1]] * 5, "modal": False}

    result = summarize([{"items": [one(-4)]}, {"items": [one(0)] * 3}], True)
    assert result["summary.csv"][0]["donor_bias_um"] == -1000
    assert result["summary.csv"][0]["donor_mae_um"] == 1000
    assert all(r["delta_um"] == 0 for r in result["pairs.csv"])
