import pytest
import torch
from draw_closed_lengths import ARMS, factors, project, proposals
from predict_stitch_program import read


def test_donor():
    t = factors([0, ["gather", 1, 1.35], ["gather", 0, 1.2]])
    torch.testing.assert_close(t, torch.tensor([[1.0, 1.0], [1.0, 1.35], [1.2, 1.0]]))
    with pytest.raises(ValueError):
        factors([["ease", 0, 0.02]])


def test_rejected(tmp_path):
    f = tmp_path / "sample.json"
    d = proposals(None, None, None, None, None, {"status": "limit"}, [])
    project((f, {"rank": 1}, d, []))
    assert all(
        read(f)["solutions"][m][k]["status"] == "generation_rejected"
        for m in ARMS
        for k in ("independent", "equal")
    )
