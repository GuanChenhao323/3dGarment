import pytest

from experiments.structure import ring_cross as g


def test_fixed_banks_and_diagonal():
    rows = {m: {"initial": [i], "kept": [i], "score": m} for i, m in enumerate(g.RULES)}
    archive = {"proposals": rows}

    def decode(ids, m):
        return {"initial": sorted(ids), "kept": sorted(ids), "score": m}

    out = g.cross(archive, decode)
    assert (
        len(out) == 9
        and out["plain_old"]["score"] == "old"
        and out["plain_old"]["kept"] == [1]
    )
    with pytest.raises(ValueError):
        g.cross(archive, lambda ids, m: rows[m])
    rows["plain"]["score"] = "wrong"
    with pytest.raises(ValueError):
        g.cross(archive, decode)
