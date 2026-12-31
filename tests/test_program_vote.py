import numpy as np

from experiments.structure import program_vote as p


def test_reindex_donor_under_permutation():
    g = {
        "meta": {"n_panels": 2, "n_stitches": 2},
        "panels": [{"name": s, "edges": [0, 1, 2]} for s in ("p", "q")],
        "stitches": [[["q", 2], ["p", 0], 1], [["p", 2], ["q", 0], 0]],
    }
    y = p.encode({**g, "relations": [["gather", 0, 1.8], ["ease", 0, 0.06]]})
    assert y == [[4, 1.8], [1, 0.06]]
    h = {**g, "stitches": [[b, a, f] for a, b, f in reversed(g["stitches"])]}
    assert p.key(g) == p.key(h)
    assert p.peers.pack(h, p.decode(h, y)) == [["ease", 1, 0.06], ["gather", 1, 1.8]]
    h["stitches"][0][2] ^= 1
    assert p.key(g) != p.key(h)


def test_agreement_is_evaluated_on_receiver():
    y = np.array(
        [
            [[3, 1.5], [4, 1.5], [1, 0.05], [2, 0.05]],
            [[3, 1.52], [4, 1.52], [1, 0.07], [2, 0.07]],
        ]
    )
    x = np.array(
        [
            [[500, 80], [500, 80], [500, 80], [500, 80]],
            [[500, 80], [500, 80], [500, 80], [500, 80]],
        ]
    )
    assert p.agreement(y, x)[1, 0].tolist() == [True, False, True, False]
    y[1, 0, 0] = 4
    assert not p.agreement(y, x)[1, 0, 0]


def test_vector_mode_can_differ_from_stitch_majority_and_best_sum():
    x = [[100, 110]] * 3

    def cmd(bits):
        return [[3, 1.5] if i == "1" else [0, 0] for i in bits]

    pool = [
        (i, x, cmd(s))
        for i, s in enumerate(
            ["111"] * 3 + ["100"] * 2 + ["010"] * 2 + ["001"] * 2 + ["000"] * 2
        )
    ]
    y, t = p.vote(pool, x)
    assert y == {"marginal": cmd("000"), "sum": cmd("000"), "whole": cmd("111")}
    assert t["max_support"] == 3 and t["sum_support"] == 2
    z, _ = p.vote(
        pool[:-2] + [(11, x, cmd("000")), (12, x, cmd("000")), (13, x, cmd("000"))], x
    )
    assert z["whole"] == cmd("000")
