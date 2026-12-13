import pytest
import torch
from predict_part_aux import verify_weights
from train_port_stream import Plan


def test_compare():
    a, b = Plan(4), Plan(4)
    b.load_state_dict(a.state_dict())
    verify_weights(a, b)
    with torch.no_grad():
        b.next_event.bias[0] += 1e-5
    with pytest.raises(ValueError):
        verify_weights(a, b)
