from experiments.structure.grade_choose_drawing import cell


def test_cross_keeps_drawings():
    row = {
        "choice": {"choose_a": 0, "choose_b": 1},
        "panels": [2, 3],
        "scores": {
            "geometry_procedure": {"joint": 0},
            "program_procedure": {"joint": 0},
            "program_emitted": {"joint": 1},
        },
    }
    assert cell(row, "mixed", "choose_a") == cell(row, "lookup", "choose_a")
    assert cell(row, "mixed", "choose_b") == {"program": 1, "panels": 3, "joint": 1}
    assert cell(row, "lookup", "choose_b") == {"program": 1, "panels": 3, "joint": 0}
