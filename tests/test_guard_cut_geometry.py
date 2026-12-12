import sys
from pathlib import Path

import numpy as np

from sewable.core.geometry import Line
from sewable.core.pattern import Panel, Pattern

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from guard_cut_geometry import failures, groups, guarded


def rect(name, width=100, height=60):
    v = np.array([[0.0, 0], [width, 0], [width, height], [0, height]])
    ep = [(i, (i + 1) % 4) for i in range(4)]
    return Panel(name, v, ep, [Line(v[a], v[b]) for a, b in ep])


def test_coupling_includes_initially_valid_seams():
    p = Pattern("x", {k: rect(k) for k in "abc"}, [])
    ops = [["seam_equal", ["a", 0], ["b", 0]], ["seam_equal", ["b", 1], ["c", 0]]]
    step = {("a", 1): None, ("b", 1): None, ("c", 0): None}
    blocks, seams = groups(p, ops, step, True)
    assert len(blocks) == 1 and seams == [[0, 1]]


def test_backtrack_only_the_collapsing_block():
    p = Pattern(
        "x",
        {
            "a": rect("a", 8),
            "b": rect("b", 100),
            "c": rect("c", 120),
            "d": rect("d", 100),
        },
        [],
    )
    ops = [["seam_equal", ["a", 1], ["b", 0]], ["seam_equal", ["c", 0], ["d", 0]]]
    step = {("a", 1): np.array([-10.0, 0]), ("c", 1): np.array([-10.0, 0])}
    # Moving the first vertex past its neighbor improves length but crosses the outline.
    whole, l1 = guarded(p, ops, False, step=step)
    local, l2 = guarded(p, ops, True, step=step)
    assert not failures(local) and not failures(whole)
    assert l1[0] > 0 and l2[0] > 0 and l2[1] == 0
    assert (
        local.panels["c"].vertices[1, 0] == 110
        and whole.panels["c"].vertices[1, 0] > 110
    )
    assert p.panels["a"].vertices[1, 0] == 8
