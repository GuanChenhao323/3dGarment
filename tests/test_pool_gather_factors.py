import json
from pathlib import Path


def test_refine_uses_disjoint_segments_and_preserves_unanimous_disagreements(
    monkeypatch,
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from pool_gather_factors import refine

    pairs = [(["skirt", i], ["waist", i]) for i in range(3)]
    original = json.dumps({"constraints": [["gather", a, b, 1.4] for a, b in pairs]})
    stitches = [[b, a, 0, 100, long] for (a, b), long in zip(pairs, (120, 140, 120))]

    def run(rows):
        return refine(
            {"geometry_text": json.dumps({"stitches": rows})}, original, "localized"
        )

    adjusted, log = run(stitches)
    assert len(log) == 1 and log[0]["votes"] == [1, 2]
    assert [r[3] for r in json.loads(adjusted)["constraints"]] == [1.2] * 3
    assert run(stitches + [stitches[0]]) == (original, [])
    stitches[1][-1] = 120
    assert run(stitches) == (original, [])
