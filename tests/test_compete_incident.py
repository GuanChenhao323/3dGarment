import numpy as np
from compete_incident import Catalog, compete
from propose_bundle_graphs import Search
from train_incident import dictionary, training


def test_multiple_target_realizations_against_wrong_rival():
    keys = [("a",), ("b",), ("c",), ("a", "b"), ("a", "c")]
    vocab = [
        [(), (1, 0, 0), (1, 1, 0)],
        [(), (1, 0, 0)],
        [(), (1, 0, 0)],
        [(), ((0, 0, 1),)],
        [(), ((0, 0, 1),), ((1, 0, 1),)],
    ]
    s = Search(keys, vocab)
    y = np.array([[1, 4, 5, 8, 9], [1, 3, 6, 7, 10], [2, 4, 6, 8, 11]])
    trained, _ = training(s, y)
    ctx = Catalog({"dict": dictionary(trained), "keys": keys, "vocab": vocab})
    truth = ({"x": 3, "y": 3}, [(("x", 0), ("y", 0), 1)])
    rng = np.random.default_rng(77)
    scores = {str(i): rng.random(ctx.n) for i in range(5)}
    scores["tie"] = np.ones(ctx.n)
    for selected in (0, 2):
        old = s.unpack(y[selected], s.ind, s.ind)
        correct, results = compete(ctx, s.ind, truth, scores, old)
        assert correct == int(selected == 0)
        for k, z in scores.items():
            a, b, c = [z[ctx.locations(r)].sum() for r in y]
            assert np.isclose(results[k]["cost"], min(a, b))
            assert np.isclose(results[k]["rival"], a if selected == 0 else c)
        assert results["tie"]["status"] == "tie"
