from experiments.structure.rank_command_capacity import vector_score


def test_one_vector_for_parallel_seams():
    bundle = ((0, 0, 0), (1, 1, 2))
    op = ["ease", 0, 0.0]
    target = [("ease", True, 0.0, 100.0), ("ease", False, 0.0, 100.0)]
    assert vector_score(bundle, [[op, 0], [0, op]], target)[0] == 1
    assert vector_score(bundle, [[op, op]], target)[0] == 4
    assert vector_score(bundle, [[op, op]], target[::-1])[0] == 2
