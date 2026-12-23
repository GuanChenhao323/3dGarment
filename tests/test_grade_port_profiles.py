from experiments.structure import grade_port_profiles as z


def test_gate_and_paired_transitions():
    def gate(n, c):
        return z.decision(
            {k: {"graph": v} for k, v in zip(z.ARMS, [6, n, 9], strict=True)},
            {"original": {"contour": 10}, "profile": {"contour": c}},
        )["advance"]

    assert gate(8, 9) and not gate(9, 10) and not gate(8, 8)
    rows = []
    for i in range(500):
        s = {
            k: {
                "graph": int(i == 0) if k == "original" else int(i == 1),
                "contour": 0,
                "profiles": 1,
                "mix": 1,
            }
            for k in z.ARMS
        }
        rows.append(
            {
                "scores": dict.fromkeys(z.gen.model.ARMS, s),
                "novel": i < 42,
                "unseen": i < 111,
            }
        )
    pairs = z.tables(rows)["port_profiles_pairs.csv"]
    assert pairs[0]["rise"] == pairs[0]["fall"] == 1
