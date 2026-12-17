"""Synthetic controls for the downstream diagnostic."""

import copy
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pytest

from sewable.gen.schema import text_to_pattern
from sewable.gen.stitch_program import compact, expand
from tests.test_stitch_program import panels

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from summarize_generated_assembly import run
from trace_generated_assembly import edit, graph_for


def test_gather_edit_preserves_order_and_parent():
    # Continuous projection initializes a process-wide HiGHS scheduler.
    # Keep it separate from the single-thread MILP planner as in production.
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:
        worker.submit(_check_edit).result()


def _check_edit():
    g = panels()
    p = text_to_pattern(compact(g))[0]
    ops = expand(g, [0, 0, ["gather", 1, 1.25]])
    before = copy.deepcopy(ops)
    original = compact(p.to_json())
    x, new, detail = edit(p, ops)
    assert before == ops and original == compact(p.to_json())
    assert new[:2] == ops[:2] and new[2][:3] == ["gather", ["b", 2], ["a", 2]]
    assert new[2][3] == pytest.approx(1.3125)
    assert detail["max_l1_mm"] <= 10.00001
    assert detail["final_error_mm"] < detail["initial_error_mm"]
    assert not graph_for(x, new).validate_against(x)
    new[2][1][0] = "unknown"
    with pytest.raises(ValueError):
        graph_for(x, new)


def test_reject_mixed_control_protocol(tmp_path):
    controls = tmp_path / "controls"
    controls.mkdir()
    (tmp_path / "protocol.json").write_text("{}")
    (controls / "protocol.json").write_text('{"base":"wrong"}')
    with pytest.raises(ValueError, match="Wrong control protocol"):
        run(tmp_path, controls)
    assert not (tmp_path / "rollup.csv").exists()


def test_intersections_exclude_virtually_shared_seam_vertices():
    import numpy as np
    from diagnose_assembly_stages import nonlocal_hits

    faces = np.arange(9).reshape(3, 3)
    nodes = np.array([0, 1, 2, 3, 4, 0, 6, 7, 8])
    hits = np.array([[0, 1], [1, 2], [2, 0]])
    assert nonlocal_hits(faces, nodes, hits).tolist() == [False, True, True]
    assert nonlocal_hits(faces, nodes, hits[:0]).size == 0
