"""Exercise slot alignment, normalization, constrained decoding and admissibility."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
torch = pytest.importorskip("torch")
from decode_aligned_quotas import choose, collapse
from grade_aligned_quotas import fits
from train_aligned_quotas import Slots, encode

A = (1, 0, 2)
B = (0, 1, 2)
C = (1, 1, 1)
ROWS = [[("a", A), ("c", B)], [("a", A), ("b", C), ("c", B)], [("b", C)]]


@pytest.mark.parametrize("mode", ["ordinal", "aligned"])
def test_train_slots(mode):
    vocab, labels = encode(ROWS, mode)
    model = Slots(4, vocab)
    x = torch.eye(4)[:3]
    # Replay the same dropout mask in both training-mode forward calls.
    state = torch.get_rng_state()
    z = model.net(x)
    true = 0
    start = 0
    for j, v in enumerate(vocab):
        true = true + torch.nn.functional.cross_entropy(
            z[:, start : start + len(v)], labels[:, j] - start
        )
        start += len(v)
    torch.set_rng_state(state)
    out = model.loss(x, labels)
    torch.testing.assert_close(out, true)
    params = tuple(model.parameters())
    expected = torch.autograd.grad(true, params)
    out.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    for p, grad in zip(params, expected, strict=True):
        torch.testing.assert_close(p.grad, grad, atol=1e-6, rtol=1e-5)
    assert fits(vocab, [C]) and not fits(vocab, [C] * 4)
    if mode == "aligned":
        assert vocab == [[(0, 0, 0), q] for q in [A, C, B]]
        assert labels.tolist() == [[1, 2, 5], [1, 3, 5], [0, 3, 4]]
    with pytest.raises(ValueError):
        encode([[("b", B), ("a", A)]], "aligned")


def test_solve():
    vocab, _ = encode(ROWS, "ordinal")
    rng = np.random.default_rng(1212)
    for cap in (0, 1, 2):
        for _ in range(10):
            z = rng.normal(size=sum(map(len, vocab)))
            raw, chosen, v = choose(vocab, z, cap)
            scores = []
            for ids in product(*(range(len(s)) for s in vocab)):
                live = 0
                for a, b, _ in collapse(vocab, ids):
                    live += a - b
                    if not 0 <= live <= cap:
                        break
                else:
                    if live == 0:
                        scores.append(
                            (
                                z[
                                    np.cumsum([0] + list(map(len, vocab[:-1]))) + ids
                                ].sum(),
                                ids,
                            )
                        )
            best, p = max(scores)
            assert best == pytest.approx(v)
            assert tuple(chosen) == p
            assert len(raw) == len(chosen)
    with pytest.raises(ValueError):
        choose(vocab, [0])
