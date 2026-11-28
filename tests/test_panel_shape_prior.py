from pathlib import Path

import numpy as np


def test_shape_displacement_is_translation_equivariant_after_projection(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from panel_shape_prior import gaussian, restore

    t = np.linspace(1, 8, 100)
    panels = np.column_stack((t, 0 * t, t, t + 1, 2 * t, t + 2))
    model = gaussian(panels, panels, "translation_free")
    model["translation_free"] = True
    damaged = panels[55].reshape(-1, 2).copy()
    damaged[0, 1] += 4
    shift = np.array([50.0, -35.0])
    result = restore({"verts": damaged}, model)
    shifted = restore({"verts": damaged + shift}, model) - shift
    np.testing.assert_allclose(result, shifted, atol=1e-7)
    assert np.max(np.abs(damaged - result)) > 1
    assert np.max(np.linalg.norm(damaged - result, axis=1)) <= 5


def test_shape_target_preserves_original_control_budget(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from localize_seam_repairs import localized

    from sewable.solver.fixtures import bodice_case

    p, graph = bodice_case(dims=False)
    target = p.copy()
    for panel in target.panels.values():
        panel.vertices[:, 0] += 20
        panel.sync_edges()
    repaired, info = localized(p, graph, "group_l1", 0.98, motion_target=target)
    assert info["feasible"]
    max_move = max(
        np.linalg.norm(repaired.panels[name].vertices - panel.vertices, axis=1).max()
        for name, panel in p.panels.items()
    )
    assert 1 < max_move <= 5.00001
