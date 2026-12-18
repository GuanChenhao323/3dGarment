from select_contact_swap import accept


def test_need_accepted_edit_and_break_ties_in_favor_of_host():
    fail = {"accepted": False}
    good = {"accepted": True, "motion": 7600}
    small = {"accepted": True, "motion": 7599}
    assert accept(fail, good)
    assert accept(good, small)
    assert not accept(small, good)
    assert not accept(good, good)
    assert not accept(fail, fail)
    assert not accept(good, fail)
