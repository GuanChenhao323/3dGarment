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
        "pass_both": 1,
        "both_block": 1,
        "unknown": 1,
        "already_missing": 1,
        "link_blocks": 1,
        "panel_blocks": 1,
        "conflict": 2,
        "release_panels": 3,
        "release_links": 3,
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


def test_partition_matches_nested_search_and_raw_predictions():
    from tests.test_plan_evidence_tables import read

    support = {(r["support"], r["hints"]): r for r in read("masked_support")}
    families = read("masked_families")
    primary = {
        r["support"]: r for r in read("masked_plans") if r["method"] == "typed_initial"
    }
    assert len(families) == 24 and len(support) == 12
    for row in families:
        group = row["support"]
        k = row["stage"]
        assert (
            row["unknown"] == 0 and row["pass_both"] == support[group, row["lock"]][k]
        )
        assert row["already_missing"] == row["n"] - support[group, "empty"][k]
        assert row["n"] == sum(
            row[t]
            for t in (
                "pass_both",
                "already_missing",
                "conflict",
                "panel_blocks",
                "link_blocks",
                "both_block",
            )
        )
        assert row["pass_both"] + row["release_links"] == row["panel_only"]
        assert row["pass_both"] + row["release_panels"] == row["link_only"]
        assert row["pass_both"] >= primary[group]["oriented" if k == "ordered" else k]
