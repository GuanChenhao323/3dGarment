"""Keep native simulator stitch IDs when reading the frozen two-sided sewing graph."""

import json
import math
from itertools import pairwise
from pathlib import Path

from sewable.core.pattern import load_garmentcode


def load_indexed_native(spec, derive_flip=False):
    data = spec if isinstance(spec, dict) else json.loads(Path(spec).read_text())
    pattern = load_garmentcode(data, derive_flip=derive_flip)
    native = data["pattern"]["stitches"]
    visible = [(i, row) for i, row in enumerate(native) if len(row) == 2]
    indexed = {}
    for (index, row), stitch in zip(visible, pattern.stitches, strict=True):
        refs = []
        for side in row:
            name, edge = side["panel"], side["edge"]
            panel = pattern.panels[name]
            if panel.meta.get("reversed"):
                edge = len(panel.edges) - 1 - edge
            refs.append((name, edge))
        if refs != [stitch.a, stitch.b]:
            raise ValueError("Native and parsed stitch endpoints disagree")
        indexed[index] = stitch
    return pattern, indexed


def material_registrations(spec, graph):
    """Map graph edge fractions to native stitch order and sewing directions."""
    pat, indexed = load_indexed_native(spec)
    lookup = {frozenset((s.a, s.b)): (i, s) for i, s in indexed.items()}
    if len(lookup) != len(indexed):
        raise ValueError("Ambiguous native stitch references")
    marks = {}
    for c in graph.by_type("notch_pair"):
        a, b = c.edge_refs()
        key = frozenset((a, b))
        if key not in lookup:
            raise ValueError(
                f"{c.id}: material marks do not identify a visible native stitch"
            )
        index, stitch = lookup[key]
        fractions = {a: float(c.args["s"]), b: float(c.args["t"])}
        u, v = (
            1 - fractions[r] if pat.panels[r[0]].meta.get("reversed") else fractions[r]
            for r in (stitch.a, stitch.b)
        )
        # The native reader reverses its first edge on every ordinary two-sided stitch.
        # Three-element native stitches are outside the frozen visible graph.
        uv = (1 - u, v)
        if not all(math.isfinite(f) and 0 <= f <= 1 for f in uv):
            raise ValueError(f"{c.id}: invalid material fraction")
        if uv in ((0.0, 0.0), (1.0, 1.0)):
            continue  # Already paired by construction.
        marks.setdefault(index, set()).add(uv)
    result = {}
    for index, pairs in marks.items():
        ordered = [(0.0, 0.0), *sorted(pairs), (1.0, 1.0)]
        if any(x >= u or y >= v for (x, y), (u, v) in pairwise(ordered)):
            raise ValueError(
                f"Crossing or conflicting material marks on native stitch {index}"
            )
        result[index] = ordered[1:-1]
    return result
