import torch

from scripts.train_ease_count import assign


def test_keep_all_measured_gathers_even_at_lower_boundary():
    measured = torch.tensor(
        [[0, 0], [1, 0.04], [3, 0.09531], [2, 0.08], [4, 0.09531], [2, 0.04]]
    )
    result, meta = assign(measured, 2)
    assert meta["totals"] == [2, 2, 2] and meta["taken"] == 1
    torch.testing.assert_close(result[:5], measured[:5])
    assert result[5].tolist() == [0, 0] and measured[5, 0] == 2
