import torch
from anonymous_pattern import CLOSE, OPEN, VOCAB
from predict_position_stream import PositionOnly


def test_canonical_logits_leave_only_first_class_code():
    x = torch.arange(VOCAB).float().view(1, -1)
    z = PositionOnly(torch.nn.Identity())(x)
    assert torch.equal(z[0, : OPEN + 1], x[0, : OPEN + 1])
    assert z[0, CLOSE] == CLOSE
    assert z[0, OPEN + 1 : CLOSE].max() < -1e8
    assert z[0, CLOSE + 1 :].max() < -1e8
