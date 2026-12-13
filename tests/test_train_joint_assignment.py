import pytest
import torch
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from train_joint_assignment import (
    Assignment,
    assign,
    batch,
    compile_plan,
    inputs,
    labels,
    loss_fn,
    strip,
)

A = [OPEN + 2, OPEN, FREE, NEXT, CLOSE, FREE, CLOSE, END]
B = [OPEN, OPEN + 1, FREE, NEXT, CLOSE + 1, FREE, CLOSE, END]


def test_neutralize_and_roundtrip():
    assert all(torch.equal(x, y) for x, y in zip(inputs(A), inputs(B), strict=True))
    for t in [A, B, [OPEN, FREE, CLOSE, END]]:
        y = labels(t)
        assert compile_plan(strip(t), y[:, 0].tolist(), y[:, 2].tolist()) == t
    with pytest.raises(ValueError):
        compile_plan([OPEN, CLOSE, OPEN, CLOSE, END], [1, 0], [0, 0])


def test_global_matching():
    logits = torch.zeros(2, 2, 4)
    logits[0, 0, 1] = 7
    logits[0, 1, 2] = 6
    logits[1, 0, 0] = 5
    assert assign(strip(B), logits) == A


def test_matching_loss_ignores_padding_and_separates_bits():
    model = Assignment(2).eval()
    x = torch.zeros(2, 2)
    small = [OPEN, FREE, CLOSE, END]
    args = batch(list(map(inputs, [A, small])), "cpu")
    y = torch.nn.utils.rnn.pad_sequence(
        [labels(A), labels(small)], batch_first=True, padding_value=-1
    )
    for mode in ("separate", "joint"):
        logits = model(x, *args, mode)
        single = model(x[1:], *batch([inputs(small)], "cpu"), mode)
        assert torch.allclose(logits[1, :1, :1], single[0], atol=1e-5)
        if mode == "separate":
            assert torch.allclose(
                logits[0, 0].softmax(-1)[0], logits[0, 0].softmax(-1)[1]
            )
        loss = loss_fn(logits, y)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        )


def test_padded_nll_gradients():
    from train_joint_assignment import nll

    x = torch.randn(3, 5, 7, requires_grad=True)
    y = torch.randint(-1, 7, (3, 5))
    y[0, 1] = -1
    expected = torch.nn.functional.cross_entropy(x.transpose(1, 2), y, ignore_index=-1)
    actual = nll(x, y)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, x), torch.autograd.grad(expected, x)
    )
