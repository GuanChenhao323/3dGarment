from trace_command_transfer import stage, transition


def test_paired_overlap():
    assert [transition({"x": i}, {"x": j}, "x") for i in (0, 1) for j in (0, 1)] == [
        "neither",
        "gain",
        "loss",
        "both",
    ]


def test_separate_mapping_from_solve():
    keys = [
        "valid",
        "complete",
        "side",
        "full_rule",
        "self_pass",
        "directed",
        "cut_directed",
        "stable_cut",
        "t2",
    ]
    z = dict.fromkeys(keys, 0)
    for key in keys:
        assert stage(z) == key
        z[key] = 1
    assert stage(z) == "pass"
