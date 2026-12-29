"""Compare outline interventions to the sealed identity substitution."""

from experiments.structure.outline_factors import MODES
from tests.test_plan_evidence_tables import read


def test_effects():
    d = read("outline_factors")
    assert len(d) == 30
    for k, n in (("novel", 42), ("miss", 14), ("rescued", 28)):
        seq = {r["mode"]: r for r in d if r["group"] == k}
        assert set(seq) == set(MODES)
        a = seq["original"]
        if k != "rescued":
            [b] = [
                r
                for r in read("novel_panel_slots")
                if r["group"] == k and r["mode"] == "shape"
            ]
            for key in ("hits", "seams", "complete", "shifted"):
                assert a[key] == b[key]
        assert seq["size_aspect_shape"]["mean_um"] == 0
        for z in seq.values():
            assert (
                z["n"] == n
                and z["panels"] == a["panels"]
                and z["shifted"] <= z["panels"]
            )
            assert z["complete"] == a["complete"] + z["gains"] - z["losses"]
            assert 0 <= z["hits"] <= z["seams"] == a["seams"]
            if k != "novel":
                assert not z["losses"] and not a["complete"]
