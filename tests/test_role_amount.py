import pytest
from draw_role_amount import exchange


def test_only_amount_on_shared_donor_changes():
    a = ["gather", 1, 1.1]
    b = ["gather", 1, 2.1]
    c = ["gather", 0, 1.4]
    assert exchange([0, a, c, a], [a, 0, b, b]) == [0, a, c, b]
    assert exchange([a, 0, b, b], [0, a, c, a]) == [a, 0, b, a]
    with pytest.raises(ValueError):
        exchange([a], [])
