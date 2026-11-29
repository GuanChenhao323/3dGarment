import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np


def test_hidden_lengths_ignore_both_observed_target_values(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from evaluate_contextual_seam_lengths import fit_predictor, infer

    rows = [(i % 4 == 0, [2 * i + 30, i + 20, i, i + 1]) for i in range(80)]
    model, radius, split = fit_predictor(rows, (0, 1))
    assert split == [60, 20] and max(radius) < 1
    x = np.array([0, 0, 42, 43])
    observed = infer(model, x)
    x[:2] = [990, 2]
    np.testing.assert_array_equal(observed, infer(model, x))
    np.testing.assert_allclose(observed, [114, 62], atol=0.1)
    cal = np.array([v for held, v in rows if held])
    target_noise = cal.copy()
    target_noise[:, :2] += 50
    _, masked_radius, _ = fit_predictor(rows, (0, 1), calibration_views=[target_noise])
    np.testing.assert_array_equal(masked_radius, radius)
    context_noise = cal.copy()
    context_noise[:, 2:] += 10
    _, context_radius, _ = fit_predictor(
        rows, (0, 1), calibration_views=[context_noise]
    )
    assert min(context_radius) > 9
    assert fit_predictor(rows[:16], (0, 1)) is None


def test_robust_context_limits_effect_of_a_damaged_conditioning_edge(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from evaluate_contextual_seam_lengths import fit_predictor, infer

    rows = [(i % 4 == 0, [2 * i, i + 8, i + 4, i, i + 2, i - 2]) for i in range(80)]
    clean = np.array([84, 50, 46, 42, 44, 40])
    damaged = clean.copy()
    damaged[[0, 1, 3]] += [100, -20, 30]
    robust, _, _ = fit_predictor(rows, (0, 1), robust=True)
    ridge, _, _ = fit_predictor(rows, (0, 1))
    assert abs(infer(robust, damaged)[0] - 84) < 2
    assert abs(infer(ridge, damaged)[0] - 84) > 10


def test_registered_generator_confirmation_counts_abstentions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from register_contextual_promotions import register, score

    a, b = ["p", 0], ["q", 0]
    before, after = ["ease", a, b, 0.09], ["gather", a, b, 1.11]
    truth = json.dumps({"constraints": [after]})

    def dump_rows(path, rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        args = SimpleNamespace(
            out=root,
            records=root / "inputs",
            roster=root / "roster",
            evidence=root / "proposals",
            raw=root / "generated",
        )
        args.roster.write_text(json.dumps({"ids": ["a", "b", "c"]}))
        args.evidence.write_text(
            json.dumps(
                {
                    "policy": "masked-length-ease-to-gather-v1",
                    "changes": [
                        {"id": gid, "edges": [a, b], "before": before, "after": after}
                        for gid in ("a", "b")
                    ],
                }
            )
        )
        dump_rows(
            args.records,
            [
                {
                    "id": gid,
                    "geometry_text": json.dumps({"stitches": [[a, b, 1, 109, 100]]}),
                    "messages": [{"content": [{"text": truth}]}],
                }
                for gid in ("a", "b", "c")
            ],
        )
        register(args)
        dump_rows(
            args.raw,
            [
                {"id": "a", "text": json.dumps({"constraints": [before]})},
                {"id": "b", "text": truth},
            ],
        )
        score(args)
        z = json.loads((root / "score.json").read_text())
        assert (z["population"], z["candidates"], z["seams"]) == (3, 2, 2)
        assert z["counts"] == {
            "applied": 1,
            "abstained": 1,
            "gained": 1,
            "lost": 0,
            "false_promotions": 0,
        }
