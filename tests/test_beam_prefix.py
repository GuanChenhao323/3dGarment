import pytest
import torch
from anonymous_pattern import CLOSE, FREE, NEXT, OPEN, START
from beam_prefix import Prefix, choices, verify_greedy
from train_remaining_counts import Residual
from train_serial_plain import Plain


def test_branch_state_follows_parents():
    model = Prefix(Plain(5), Residual()).eval()
    x = model.image(torch.zeros(2, 5))

    def advance(tokens, memory):
        prev = torch.tensor(tokens)[:, None]
        return model.forward_plan(
            model.features(x, prev, torch.zeros(2, 1, 3, dtype=torch.long)), memory
        )

    h, state = advance([START, START], None)
    _, state = advance([OPEN, FREE], state)
    state = tuple(v[:, [1, 0]] for v in state)
    _, state = advance([NEXT, CLOSE], state)
    assert state[-1].tolist() == [[[1, 0], [0, 1]]]
    state = tuple(v[:, [0, 0]] for v in state)
    h, state = advance([OPEN, FREE], state)
    assert h[:, 0, -2:].tolist() == [[1.0, 1.0], [1.0, 0.0]]


def test_no_forced_candidate_or_reference_pick():
    assert choices([]) == {"sum": None, "mean": None}
    paths = [{"actions": [1, 2], "logp": -5}, {"actions": [1, 2, 3], "logp": -6}]
    assert choices(paths) == {"sum": 0, "mean": 1}
    verify_greedy([{"status": "limit"}], [[]])
    with pytest.raises(ValueError):
        verify_greedy([{"status": "ok", "actions": [1, 2]}], [[paths[1]]])
