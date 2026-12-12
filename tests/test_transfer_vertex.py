import pytest
import torch
from transfer_vertex import METHODS, aligned, combine, generate, location


def test_position_and_direct_receive_identical_inputs():
    base = torch.randn(4, 98)
    sides = torch.randn(4, 2, 36)
    xy = torch.randn(4, 2)
    z = combine(base, sides, "paired")
    sides[:, :, 22:] = 0
    aligned([(base, sides, xy)], [(z, xy)])
    sides[0, 0, 12] += 1
    with pytest.raises(ValueError, match="differ"):
        aligned([(base, sides, xy)], [(z, xy)])


def test_transfer_keeps_failures_without_decoding():
    row = generate(None, None, None, None, {"status": "limit"}, None)
    assert row["rules"] == {}
    for m in METHODS:
        assert row[m]["drawing"]["status"] == "limit"
        assert len(row[m]["solutions"]) == 3 and all(
            v["status"] == "generation_rejected" for v in row[m]["solutions"].values()
        )


def test_training_folders_are_distinct():
    from pathlib import Path

    tmp_path = Path("models")
    paths = {location(tmp_path, m) for m in METHODS}
    assert len(paths) == 3 and {p.name for p in paths} == {"paired", "direct"}
