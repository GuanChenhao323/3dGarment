"""Opt-in GarmentCode import following BoxMesh's stitch traversal convention.

The historical training and evaluation loaders remain unchanged. This reader is
specific to GarmentCode records. It preserves stitch order including right_wrong.
"""

import json
from pathlib import Path

from sewable.core.pattern import FormatError, Pattern, Stitch, load_garmentcode


def load_native_seams(src: str | Path | dict, name: str | None = None) -> Pattern:
    """Convert native stitch endpoints to CCW panel indices without placement guesses."""
    if isinstance(src, (str, Path)):
        path = Path(src)
        data = json.loads(path.read_text(encoding="utf-8"))
        name = name or path.stem.removesuffix("_specification")
    else:
        data = src
    raw = data.get("pattern", data)
    # Use the shared geometry decoder but keep all native records separate until
    # both panel orientation maps are known.
    payload = {**raw, "stitches": []}
    geometry = {**data, "pattern": payload} if "pattern" in data else payload
    p = load_garmentcode(geometry, name=name, derive_flip=False)
    used = set()
    for i, row in enumerate(raw.get("stitches", [])):
        if not isinstance(row, (list, tuple)) or not (
            len(row) == 2 or (len(row) == 3 and row[2] == "right_wrong")
        ):
            raise FormatError(f"Unsupported native stitch {i}")
        ends = []
        swap = len(row) == 2
        for ref in row[:2]:
            if (
                not isinstance(ref, dict)
                or not isinstance(ref.get("panel"), str)
                or type(ref.get("edge")) is not int
            ):
                raise FormatError(f"Invalid native stitch address {i}")
            key = ref["panel"]
            j = ref["edge"]
            if key not in p.panels or not 0 <= j < len(p.panels[key].edges):
                raise FormatError(f"Missing edge on native stitch {i}")
            if (key, j) in used:
                raise FormatError(f"Repeated native edge on stitch {i}")
            used.add((key, j))
            panel = p.panels[key]
            if panel.meta.get("reversed"):
                j = len(panel.edges) - 1 - j
                swap = not swap
            ends.append((key, j))
        p.stitches.append(
            Stitch(
                *ends,
                flip=swap,
                flip_source="declared",
                meta={"native_index": i, "right_wrong": len(row) == 3},
            )
        )
    p.meta["stitch_convention"] = "garmentcode_boxmesh"
    return p
