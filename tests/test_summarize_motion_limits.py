from summarize_motion_limits import choose


def test_tie_and_reversion():
    def run(lower=1, loss=0, retained=9, joint=9):
        def record(k, n):
            return {
                "method": "program",
                "support": "outside",
                "n": 10,
                "schedule": k,
                "retained_joint": n,
                "iou_sum": 9000000 - (loss if k != "direct" else 0),
                "f1_sum": 9000000,
                "retained": retained if k != "direct" else 10,
                "joint": joint if k != "direct" else 9,
            }

        scores = [record("direct", 6), record("fixed", 8), record("scaled", 8)]
        comp = [
            {
                "method": "program",
                "control": "program",
                "schedule": k,
                "baseline": "direct",
                "metric": "retained_joint",
                "group_lo": lower,
            }
            for k in ("fixed", "scaled")
        ]
        return choose(scores, comp)[0]["choice"]

    assert run(retained=10, loss=50000) == "fixed"
    assert run() == "direct"
    assert run(retained=10, lower=0) == "direct"
    assert run(retained=10, loss=50001) == "direct"
    assert run(retained=10, joint=8) == "direct"
