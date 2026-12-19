import pytest
from audit_hint_families import family, partition

from tests.test_ordered_dictionary import library


def test_each_partition_and_non_nested():
    a = partition(
        [
            (4, 4, 4, 3),
            (4, 3, 3, 1),
            (3, 3, 3, 2),
            (3, 2, 3, 1),
            (3, 3, 2, 1),
            (3, 1, 2, 1),
            (2, 2, 2, 2),
            (4, -1, 3, 3),
        ],
        3,
    )
    assert a == {
        "pass_both": 2,
        "both_block": 1,
        "unknown": 1,
        "already_missing": 1,
        "link_blocks": 1,
        "panel_blocks": 1,
        "conflict": 1,
        "release_panels": 2,
        "release_links": 2,
        "panel_only": 4,
        "link_only": 4,
    }
    with pytest.raises(ValueError):
        partition([(3, 3, 2, 3)], 3)


def test_both_families_keep_all_empty_hints():
    lib = library()
    ids = [1, -1, 6, 8, 12]
    assert family(lib, ids, 1) == [1, -1, 6, 8, -1]
    assert family(lib, ids, 2) == [-1, -1, 6, 8, 12]
