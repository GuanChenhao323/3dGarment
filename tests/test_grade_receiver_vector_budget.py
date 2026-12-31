from experiments.structure.grade_receiver_vector_budget import decision


def test_distinct_criteria():
    cap = {"receiver": 255, "median": 129}
    arms = {
        "median": {"signed": 119, "exact": 78},
        "receiver": {"signed": 124, "exact": 78},
        "fixed": {"signed": 123},
        "far": {"signed": 115},
    }
    assert decision(cap, arms) == {"select": 1, "draw": 1}
    arms["fixed"]["signed"] = 124
    assert decision(cap, arms) == {"select": 1, "draw": 0}
    cap["receiver"] = 254
    assert decision(cap, arms) == {"select": 0, "draw": 0}
