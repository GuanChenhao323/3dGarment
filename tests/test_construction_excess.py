from construction_excess import errors, total_edge_difference


def test_difference_is_signed_and_invariant_to_simultaneous_swap():
    assert errors(110, 100, 100, 110) == [20000000, 10000000, 0]
    assert errors(120, 105, 106, 97) == errors(105, 120, 97, 106)
    assert errors(100, 80, 110, 90) == [0, 10000000, 10000000]


def test_one_nanometre_more_is_a_loss():
    a = {"support": "all", "stage": "post", "method": "early", "edge_nm": 1234}
    assert total_edge_difference([a, {**a, "method": "no_ease", "edge_nm": 1233}]) == 1
