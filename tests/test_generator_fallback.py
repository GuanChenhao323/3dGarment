from experiments.structure import grade_generator_fallback as grade
from experiments.structure import predict_generator_fallback as src


def test_cut_and_command_disagreements():
    ok = {"cut": 0, "bad": 0}
    bad = {"cut": 0, "bad": 1}
    fail = {"cut": 1, "bad": 0}
    vals = {"vector": bad, "program": ok, "lookup": fail, "geometry": None}
    picks = src.select(vals)
    assert picks["both"] == {"program": 1, "lookup": 0, "geometry": 0}
    assert not any(picks["cut"].values())
    vals.update(vector=fail, program=bad)
    assert src.select(vals)["cut"]["program"] == 1
    assert src.select(vals)["both"]["program"] == 0
    vals.update(vector=ok, program=ok)
    assert not any(src.select(vals)["both"].values())


def test_decouple_choice_from_execution():
    row = {
        "scores": {
            "program": {"verified": 1},
            "vector": {"verified": 0},
            "lookup": {"verified": 0},
        },
        "choices": {"both": {"program": 0, "lookup": 1}},
    }
    assert grade.cell(row, "program_on_lookup") == {"direct": 1, "verified": 1}
    assert grade.cell(row, "both_program") == {"direct": 0, "verified": 0}
    assert grade.cell(row, "lookup_on_program") == {"direct": 0, "verified": 0}
