"""Keep native simulator stitch IDs when reading the frozen two-sided sewing graph."""

import json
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
