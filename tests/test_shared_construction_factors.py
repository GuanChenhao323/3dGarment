from pathlib import Path

import pytest


@pytest.fixture
def factors(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import infer_shared_construction_factors

    return infer_shared_construction_factors


def test_program_signatures_require_shared_activation_and_varying_values(factors):
    a, b, c, d, fixed = range(5)
    rows = []
    for i in range(18):
        x = 1.2 + (i % 3) / 10
        row = {a: (x, 0), b: (x, 0), c: (x, 4), fixed: (1.1, 0)}
        if i != 4:
            row[d] = (x, 0)
        rows.append(row)
    assert factors.linked_edges(rows) == {a: [b], b: [a], c: [a, b]}


def test_matching_ids_do_not_substitute_for_geometry_or_vocabulary(factors):
    record = {"meta": {"vocab": "sgsl-2"}, "geometry_text": "outline"}
    source = factors.view_identity({"a": record})
    assert factors.view_identity({"a": {**record, "geometry_text": "other"}}) != source
    assert factors.view_identity({"a": {**record, "meta": {}}}) != source


def test_independent_votes_exclude_shared_material_vertices(factors):
    targets = [(("a", i), ("b", i)) for i in range(4)]
    vertices = {
        (panel, i): {(panel, i), (panel, i + 1)}
        for panel in ("a", "b")
        for i in range(4)
    }
    lengths = dict.fromkeys(targets, (150, 100))
    assert factors.estimate(targets[0], targets[1:], lengths, vertices, False)[0] == 1.5
    assert factors.estimate(targets[0], targets[1:], lengths, vertices, True) is None
    for panel in ("a", "b"):
        vertices[panel, 3] = {(panel, 6), (panel, 7)}
    assert factors.estimate(targets[0], targets[1:], lengths, vertices, True) == (
        1.5,
        2,
        2,
    )


def test_dart_closure_connects_only_the_sewn_rim_and_preserves_total(factors):
    a, b = (("band", 0), ("body", 0)), (("band", 1), ("body", 3))
    dart = [["body", 1], ["body", 2], 1, 10, 10]
    obj = {
        "panels": [
            {"name": p, "verts": [None] * n} for p, n in (("band", 4), ("body", 6))
        ],
        "stitches": [[*a, 0, 35, 20], [*b, 0, 85, 60], dart],
    }
    assert factors.contiguous_run(a, [b], factors.material_vertices(obj)) == []
    run = factors.contiguous_run(a, [b], factors.material_vertices(obj, True))
    assert run == [a, b]
    # Moving a single internal mark redistributes five mm between segments.
    lengths = {a: (35, 20), b: (85, 60)}
    assert factors.run_estimate(run, lengths, True)[0] == 1.5
    assert factors.run_estimate(run, lengths, False)[0] != 1.5
    dart[2] = 0
    assert factors.contiguous_run(a, [b], factors.material_vertices(obj, True)) == []
    dart[2] = 1
    obj["stitches"].append(dart.copy())
    assert factors.contiguous_run(a, [b], factors.material_vertices(obj, True)) == []
