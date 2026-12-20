import torch

from experiments.structure.probe_contract_rank import exchange, labels


def test_swap_is_local_and_entropy_preserving():
    a, b, c, d = ("x", 1), ("x", 2), ("y", 1), ("z", 4)
    truth = {(a, b): ("gather", b, 1.1, 3), (c, d): ("ease", c, 0.1, 1)}
    assert list(labels(truth)) == [[(a, 4), (b, 3)], [(c, 1), (d, 2)]]
    x = torch.tensor(
        [
            [5, 4, 3, 2, 1, 0, -1],
            [0, 1, 2, 3, 1, 1, 1],
            [7, 6, 5, 4, 3, 2, 1],
            [1, 2, 3, 4, 5, 6, 7.0],
        ]
    ).log_softmax(1)
    p, s = exchange(x.flatten(), {a: 0, b: 1, c: 2, ("r", 7): 3}, truth)
    assert s == {
        "endpoints": 4,
        "correct": 1,
        "missing": 1,
        "ties": 0,
        "pairs": 2,
        "both_correct": 0,
        "all_correct": 0,
    }
    q = p.view(3, 4, 7)
    assert q.argmax(2).tolist() == [[0, 3, 0, 6], [4, 3, 1, 6], [1, 3, 2, 6]]
    assert torch.equal(q.sort(2).values, x.sort(1).values.expand_as(q))
