from experiments.structure import check_gather_reports as check


def test_gather_geometry_and_controls():
    check.check_controls_denominators_and_geometry_budget()


def test_gather_decision():
    check.check_split_and_decisions()


def test_gather_transition_totals():
    check.check_named_and_drawn_transitions_are_paired()
