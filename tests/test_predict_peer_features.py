import pytest
from predict_peer_features import previous, shifted


def test_shift_is_bijection():
    assert [previous(k, 4) for k in range(1, 5)] == [3, 0, 1, 2]
    with pytest.raises(ValueError):
        previous(1, 1)
    assert not shifted(None, None, None, None, None, {"peers": [0, 0]}, 3)
