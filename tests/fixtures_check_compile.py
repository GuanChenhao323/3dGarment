"""Shared fixtures for tests/test_check_*.py and tests/test_compile_*.py (agent C).

`clean_bodice` uses parameters for which core.synth.bodice_with_sleeves is actually sewable: with the
defaults the sleeve cap target length is shorter than its chord, so the cap stays straight and the
armhole seams differ by 51 mm (docs/CORE_CHANGE_REQUESTS.md, C-1).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from sewable.core import Constraint, ConstraintGraph, Panel, Pattern, Stitch, Line
from sewable.core.synth import bodice_with_sleeves, gathered_skirt
from sewable.compile.geom import reflect_panel

BODICE_KW = dict(body_w=150.0, shoulder_x=130.0, neck_x=60.0)


def clean_bodice(ease: float = 0.0, ease_type: str = "plain") -> Pattern:
    return bodice_with_sleeves(ease=ease, ease_type=ease_type, **BODICE_KW)


def seam_graph(p: Pattern, provenance: str = "harvested", r_max: float = 0.03, relabel_plain: bool = False) -> ConstraintGraph:
    """Seam relations from the stitch intent, with the long / gathered side declared as `a` (CONVENTIONS §8.1)."""
    g = ConstraintGraph(meta={"source": "test"})
    for k, s in enumerate(p.stitches):
        a, b = tuple(s.a), tuple(s.b)
        t = "plain" if relabel_plain else s.type
        if t in ("ease", "gather") and p.edge(a).length() < p.edge(b).length():
            a, b = b, a
        if t == "ease":
            c = Constraint("ease", {"a": a, "b": b, "r_max": r_max}, provenance)
        elif t == "gather":
            c = Constraint("gather", {"a": a, "b": b, "r": float(s.meta["ratio"])}, provenance)
        else:
            c = Constraint("seam_equal", {"a": a, "b": b}, provenance)
        c.meta["stitch"] = k
        g.add(c)
    return g


def add_grain(g: ConstraintGraph, p: Pattern, direction=(0.0, 1.0), provenance: str = "harvested") -> ConstraintGraph:
    for name in p.panels:
        g.add(Constraint("grain", {"panel": name, "dir": list(direction)}, provenance))
    return g


def add_folds(g: ConstraintGraph, p: Pattern, provenance: str = "harvested") -> ConstraintGraph:
    for name, pan in p.panels.items():
        for i, role in enumerate(pan.roles):
            if role == "fold":
                g.add(Constraint("fold", {"panel": name, "edge": i}, provenance))
    return g


def full_graph(p: Pattern, **kw) -> ConstraintGraph:
    g = seam_graph(p, **kw)
    add_grain(g, p)
    add_folds(g, p)
    return g


def clean_skirt() -> Pattern:
    return gathered_skirt()


def mirrored_fronts(perturb_mm: float = 0.0):
    """Left and right front halves (mirror about the CF line x = 0) stitched at CF, plus the back."""
    base = clean_bodice()
    fl = base.panels["front"].copy()
    fl.name = "front_l"
    fl.roles[5] = "seam"
    axis = {"point": [0.0, 0.0], "dir": [0.0, 1.0]}
    fr, remap = reflect_panel(fl, axis, "front_r")
    if perturb_mm:
        fr.vertices[remap[3]] = fr.vertices[remap[3]] + np.array([0.0, perturb_mm])  # move one shoulder vertex
        fr.sync_edges()
    back = base.panels["back"].copy()
    panels = {"front_l": fl, "front_r": fr, "back": back}
    st = [Stitch(("front_l", 5), ("front_r", remap[5]), flip=True, type="plain", intent_source="program"),
          Stitch(("front_l", 1), ("back", 1), flip=False, type="plain", intent_source="program")]
    p = Pattern("mirrored_fronts", panels, st, meta={"synthetic": True})
    g = seam_graph(p)
    g.add(Constraint("mirror", {"panel_a": "front_l", "panel_b": "front_r", "axis": axis}, "harvested"))
    add_grain(g, p)
    return p, g, remap


def dart_panel(leg2_shift: float = 0.0):
    """One panel with a cut-out dart at the top edge; legs are edges 3 and 4, apex vertex 4."""
    V = np.array([(0, 0), (200, 0), (200, 200), (110, 200), (100, 120), (90 - leg2_shift, 200), (0, 200)], float)
    n = len(V)
    edges = [Line(V[i], V[(i + 1) % n]) for i in range(n)]
    pan = Panel("dart_panel", V, [(i, (i + 1) % n) for i in range(n)], edges,
                roles=["hem", "seam", "seam", "dart_leg", "dart_leg", "seam", "seam"])
    st = [Stitch(("dart_panel", 3), ("dart_panel", 4), flip=True, type="plain", intent_source="program")]
    p = Pattern("dart", {"dart_panel": pan}, st)
    g = seam_graph(p)
    g.add(Constraint("dart", {"leg1": ("dart_panel", 3), "leg2": ("dart_panel", 4), "apex": ("dart_panel", 4)}, "harvested"))
    return p, g


def slot_panel():
    """U-shaped panel whose slot (10 mm) is narrower than twice the allowance: the offset overlaps itself."""
    V = np.array([(0, 0), (100, 0), (100, 100), (55, 100), (55, 20), (45, 20), (45, 100), (0, 100)], float)
    n = len(V)
    edges = [Line(V[i], V[(i + 1) % n]) for i in range(n)]
    pan = Panel("slot", V, [(i, (i + 1) % n) for i in range(n)], edges, roles=["seam"] * n)
    return Pattern("slot", {"slot": pan}, [])


def drop_first_cut_polyline(path_in: str, path_out: str) -> None:
    """Write a copy of a DXF with the first layer-1 POLYLINE (the first block's cut line) removed."""
    lines = Path(path_in).read_text().split("\n")
    out, i, removed = [], 0, False
    while i < len(lines):
        if (not removed and lines[i].strip() == "0" and i + 3 < len(lines) and lines[i + 1].strip() == "POLYLINE"
                and lines[i + 2].strip() == "8" and lines[i + 3].strip() == "1"):
            j = i
            while not (lines[j].strip() == "0" and lines[j + 1].strip() == "SEQEND"):
                j += 2
            i = j + 4  # skip SEQEND and its layer pair
            removed = True
            continue
        out.append(lines[i])
        i += 1
    assert removed
    Path(path_out).write_text("\n".join(out))
