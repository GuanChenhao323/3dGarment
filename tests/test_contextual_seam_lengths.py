import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest


def test_operator_neighbors_hide_both_lengths_and_retain_distance_ties(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from audit_contextual_operator_support import donors

    x = np.array([[4, 10, 100], [5, 12, 102], [5, 10, 999], [6, 10, 100]])
    for y in ([4, 12, 102], [4, 500, 1000]):
        np.testing.assert_array_equal(donors(x, np.array(y), (1, 2), 2), [1, 1, 1, 0])


def test_anonymous_operator_on_symmetric_sides_keeps_only_equality(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from predict_mixed_structural_seams import operator, switch_factor

    edges = (("a", 0), ("b", 2))
    equal = ["seam_equal", *map(list, edges)]
    gather = ["gather", list(edges[1]), list(edges[0]), 1.1]
    assert operator(equal, edges, ("h", "h")) == (("seam_equal", None), None)
    assert operator(gather, edges, ("h", "h")) == (None, None)
    assert operator(gather, edges, ("x", "y")) == (("gather", "y"), 1.1)
    adjusted = [*gather[:3], 1.2]
    assert switch_factor([gather], adjusted) == [adjusted]
    assert switch_factor([equal], adjusted) == [equal]
    assert switch_factor([gather], ["gather", *gather[2:0:-1], 1.2]) == [gather]
    assert switch_factor([], adjusted) == []


def test_structural_witness_is_invariant_to_identifier_and_loop_order(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from transfer_seam_topology import fingerprint, layout, seam_role

    def obj(a, b, rotate):
        parts = []
        for name, types in ((a, ["line", "quad", "line"]), (b, ["line"] * 4)):
            kinds = types[rotate:] + types[:rotate]
            parts.append(
                {
                    "name": name,
                    "verts": [[0, 0]] * len(kinds),
                    "edges": [[k] for k in kinds],
                }
            )
        i, j = (1 - rotate) % 3, -rotate % 4
        return {
            "panels": parts[::-1] if rotate else parts,
            "stitches": [[[a, i], [b, j], 1, 110, 100]],
        }, ((a, i), (b, j))

    x, ex = obj("skirt", "waist", 0)
    y, ey = obj("z", "a", 1)
    h, cx = fingerprint(layout(x))
    g, cy = fingerprint(layout(y))
    assert h == g and [cx[e] for e in ex] == [cy[e] for e in ey]
    assert seam_role(cx, ex) == seam_role(cy, ey[::-1])
    y["stitches"] = []
    assert fingerprint(layout(y))[0] != h


def test_transition_checks_the_unreplaced_side(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from evaluate_contextual_seam_lengths import stable_transition

    short, long = ["p", 0], ["q", 0]
    ref = ["ease", long, short, 0.077]
    obs = np.array([84.1, 90.6])
    pred = np.array([81.84, 90.6])
    args = ([short, long], obs, pred, [-2.19, -4.99], [True, False], ref)
    single, _ = stable_transition(*args, "replaced")
    joint, info = stable_transition(*args, "both")
    assert single[0] == "gather" and joint == ref
    assert info["ratio_range"][0] < 1.10 < info["ratio_range"][1]
    accepted, info = stable_transition(
        [short, long],
        np.array([391.4, 426.0]),
        np.array([391.4, 432.97]),
        [0, 5.21],
        [False, True],
        ref,
        "both",
    )
    assert accepted[0] == "gather" and info["ratio_range"][0] > 1.10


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
        subset = root / "subset"
        subset.mkdir()
        sub = SimpleNamespace(**{**vars(args), "out": subset, "superset": root})
        proposal = json.loads(sub.evidence.read_text())
        proposal["changes"] = proposal["changes"][:1]
        sub.evidence.write_text(json.dumps(proposal))
        register(sub)
        score(sub)
        assert json.loads((subset / "score.json").read_text())["counts"]["gained"] == 1
        modified = json.loads((subset / "protocol.json").read_text())
        modified["proposals"]["a"][0]["after"][3] += 0.01
        (subset / "protocol.json").write_text(json.dumps(modified))
        with pytest.raises(ValueError, match="outside"):
            score(sub)
