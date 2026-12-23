import pytest

from experiments.structure import reader_overlap as s


def case():
    proofs = {m: [1, 4] for m in s.METHODS}
    proofs["pooled"] = [4, 2]
    counts = {
        k: {"seams": int(k != "gather"), k: int(k == "seam_equal")}
        for k in s.src.old.KINDS
    }
    counts["ease"]["gather"] = 1
    return {
        "scores": {
            p: {
                m: {k: int(min(proofs[m]) >= i) for i, k in enumerate(s.FIELDS, 2)}
                for m in s.METHODS
            }
            for p in s.src.SETS
        },
        "counts": {m: counts for m in ("direct", "tree")},
        "proofs": proofs,
    }


def test_complementary_lists():
    z = s.analyze(case())
    assert z["scores"]["supplied"]["list"]["amount"] == 0
    assert z["scores"]["supplied"]["seam"]["amount"] == 1
    assert z["masks"]["tree"] == 2 and z["stats"]["tree"]["sole_flip"] == 1
    assert "seam" not in z["scores"]["flat"]


def test_inconsistent_proof():
    data = case()
    data["proofs"]["tree"] = [4, 4]
    with pytest.raises(ValueError, match="Wrong identity"):
        s.analyze(data)
