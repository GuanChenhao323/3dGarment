from predict_gather_regret import MODES, project
from predict_stitch_program import read


def test_rejection_counted(tmp_path):
    path = tmp_path / "test.json"
    r = {"status": "generation_rejected"}
    project(
        (
            path,
            {},
            {"independent": {"drawing": r}},
            {"trace": [], "solutions": {"median": r}},
            True,
        )
    )
    assert read(path)["solutions"] == {k: r for k in MODES}
