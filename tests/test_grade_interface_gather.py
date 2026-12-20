from grade_interface_gather import METHODS, summarize


def event(hit, group=("a", "b"), size=2):
    return {
        "hits": {m: int(m in hit) for m in METHODS},
        "other": True,
        "directed": True,
        "errors": dict.fromkeys(METHODS, 0.5),
        "key": group,
        "size": size,
        "support": 10,
    }


def test_interface_is_one_vote_and_union_cannot_change_correspondence():
    rows = [event({"image"}), event({"shared"})]
    t, s = summarize(rows, True, 2)
    assert t["multi_interfaces"] == 1 and t["multi_seams"] == 2
    assert t["union_full"] == 1 and t["old_full"] == 0 and t["perfect_full"] == 1
    assert s["shared"]["multi_success"] == 0 and s["shared"]["multi_hits"] == 1
    assert summarize(rows, False, 2)[0]["union_full"] == 0


def test_reversed_role_does_not_count_and_unmatched_never_full():
    rows = [event({"shared"}, size=1), dict(event(set()), directed=False)]
    t, s = summarize(rows, True, 2)
    assert t["directed"] == t["single_seams"] == 1
    assert t["perfect_full"] == 0 and s["shared"]["single_success"] == 1
    assert not summarize([], False, 0)[1]["shared"]["full_rule"]


def test_zero_bonus_for_successful_modal_seam():
    e = event({"shared"})
    e["other"] = False
    t, s = summarize([e], True, 1)
    assert t["directed"] == 1 and t["all_seams"] == 0
    assert s["shared"]["full_rule"] == 1 and s["shared"]["other"] == 0


def test_empty_archive_counters_still_compare_and_do_not_hide_mismatches():
    import pytest
    from grade_interface_gather import check_previous

    totals, scores = summarize([], False, 3)
    prev = {
        "totals": {"any_full": 0, "perfect_numbers_full": 0},
        "scores": {m: {"full_rule": 0} for m in METHODS},
    }
    check_previous([], totals, scores, prev)
    with pytest.raises(ValueError):
        check_previous([event(set())], totals, scores, prev)
