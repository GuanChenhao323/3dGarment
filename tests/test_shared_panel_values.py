from experiments.structure.shared_panel_values import vote


def test_coverage_mode_and_empty():
    d = {0.1: 6, 0.01: 4, 0.02: 5}
    assert vote(d, 0.021, 200, "ease") == 0.02
    assert vote(d, 0.021, 200, "ease", True) == 0.1
    assert vote({}, 0.05, 200, "ease") == 0.05
    assert vote({}, None, 200, "seam_equal") is None


def test_gather_support():
    assert vote({1.1: 4, 1.2: 3, 1.21: 2}, 1.1, 250, "gather") == 1.2
    assert vote({1.1: 5, 1.2: 5}, 1.18, 250, "gather") == 1.2
