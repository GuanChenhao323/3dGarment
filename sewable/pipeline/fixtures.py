"""Small garments for pipeline tests and demos (mm, GarmentCode-style placement, y up, front +z).

`tank_top`  two-panel sleeveless top (front + back): side seams below the armholes and shoulder seams, neck
            and armholes open. Fits `body.procedural_body()`. Flips are derived from the 3D placement.
`square_sheet`  single square panel (hanging-cloth test).
"""
from __future__ import annotations

import numpy as np

from ..core import Pattern, Panel, Stitch, Line, derive_flips_from_placement


def _loop_panel(name, verts, roles, placement):
    V = np.asarray(verts, float)
    n = len(V)
    edges = [Line(V[i], V[(i + 1) % n]) for i in range(n)]
    return Panel(name, V, [(i, (i + 1) % n) for i in range(n)], edges, placement, roles=list(roles))


def tank_top(width: float = 620.0, height: float = 560.0, shoulder: float = 190.0, armhole: float = 210.0,
             top_y: float = 1520.0, z: float = 170.0) -> Pattern:
    W, H, s, a = width, height, shoulder, armhole
    hs = H - a
    verts = [(0, 0), (W, 0), (W, hs), (W, H), (W - s, H), (s, H), (0, H), (0, hs)]
    roles = ["hem", "seam", "opening", "seam", "opening", "seam", "opening", "seam"]
    y0 = top_y - H
    front = _loop_panel("front", verts, roles, {"translation": [-W / 2, y0, z], "rotation": [0, 0, 0]})
    back = _loop_panel("back", verts, roles, {"translation": [W / 2, y0, -z], "rotation": [0, 180, 0]})
    st = [Stitch(("front", 1), ("back", 7), type="plain", intent_source="program"),   # side seam, body left
          Stitch(("front", 7), ("back", 1), type="plain", intent_source="program"),   # side seam, body right
          Stitch(("front", 3), ("back", 5), type="plain", intent_source="program"),   # shoulder, body left
          Stitch(("front", 5), ("back", 3), type="plain", intent_source="program")]   # shoulder, body right
    p = Pattern("tank_top", {"front": front, "back": back}, st, meta={"synthetic": True})
    derive_flips_from_placement(p)
    return p


def square_sheet(size: float = 400.0) -> Pattern:
    V = [(0, 0), (size, 0), (size, size), (0, size)]
    sheet = _loop_panel("sheet", V, ["hem"] * 4, {"translation": [-size / 2, 0, 0], "rotation": [-90, 0, 0]})
    return Pattern("square_sheet", {"sheet": sheet}, [], meta={"synthetic": True})
