from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from trace_factor_repair_transfer import paired_ratio


def test_common_alignment_recovers_translation_without_edited_region():
    scan = pytest.importorskip("test_cap_scan_translation")
    from scipy.spatial import cKDTree

    xyz = np.array(
        [[x, y, z] for x in (150, 180, 210) for y in (0, 30, 60) for z in (0, 30, 60)],
        dtype=float,
    )
    changed = np.array([[0.0, 0.0, 0.0]])
    keep, repair = (cKDTree(np.vstack((xyz, changed + t))) for t in (-2, 2))
    displacement = np.array([3.0, 0.0, -2.0])
    observed = np.vstack((xyz, changed + 8)) + displacement
    assert np.allclose(
        scan.align_translation(observed, cKDTree(changed), [keep, repair]),
        -displacement,
    )


def test_local_region_excludes_a_cross_half_torso_join(tmp_path, monkeypatch):
    local = pytest.importorskip("score_cap_local_surfaces")
    pairs = [
        (f"{s}_sleeve_{h}", f"{s}_{h}torso")
        for s in ("left", "right")
        for h in ("f", "b")
    ]
    pairs.append(("left_sleeve_b", "left_ftorso"))
    stitches = [[{"panel": a}, {"panel": b}] for a, b in pairs]
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"pattern": {"stitches": stitches}}))
    (tmp_path / "case_sim_segmentation.txt").write_text(
        "\n".join(f"stitch_{i}" for i in range(5))
    )
    pts = np.arange(15).reshape(5, 3)
    monkeypatch.setattr(local, "read_obj", lambda path: (pts, None))
    chosen, _ = local.cap_sites(tmp_path / "mesh.obj", "case", spec)
    assert np.array_equal(chosen, pts[:4])


def test_paired_interval_counts_joins_but_resamples_whole_designs():
    rows = {"a": [3, 2, 0], "b": [1, 0, 1], "c": [0, 0, 0]}
    r = paired_ratio(rows)
    assert (r["denominator"], r["gains"], r["losses"]) == (4, 2, 1)
    assert r["difference_pp"] == 25
    assert np.allclose(r["ci95_pp"], [-100, 200 / 3])


def test_front_projection_discards_only_depth_and_uses_a_shared_body_frame():
    drape = pytest.importorskip("drape_cap_intent_pairs")
    verts = np.array([[0.0, 0.0, 0.0], [16.0, 0.0, 0.0], [0.0, 18.0, 0.0]])
    faces = np.array([[0, 1, 2]])
    masks = drape.silhouette(
        [(verts, faces), (verts + [0, 0, 6], faces), (verts + [4, 0, 0], faces)]
    )
    assert np.array_equal(masks[0], masks[1])
    assert (masks[0] ^ masks[2]).any()


def test_retrieval_compares_only_against_the_other_realization():
    drape = pytest.importorskip("drape_cap_intent_pairs")
    coordinates = {"plain0": 0.0, "plain1": 2.0, "gather0": 9.0, "gather1": 10.0}
    d = {
        k: abs(coordinates[k[0]] - coordinates[k[1]])
        for k in combinations(sorted(coordinates), 2)
    }
    assert drape.margins(d) == {
        "plain0": 8.0,
        "plain1": 5.0,
        "gather0": 6.0,
        "gather1": 9.0,
    }
