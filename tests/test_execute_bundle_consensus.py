import pytest
from execute_bundle_consensus import restore


def test_restore_only_ease():
    g = ["gather", 1, 1.23]
    e = ["ease", 0, 0.09]
    assert restore([g, 0, 0, 0], [e, e, g, 0]) == [g, e, 0, 0]
    with pytest.raises(ValueError):
        restore([g], [])
    with pytest.raises(ValueError):
        restore([e], [e])
