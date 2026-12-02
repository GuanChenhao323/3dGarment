"""Increase or decrease sleeve gathering relative to a saved, repaired pattern."""

import argparse
import json
import math
from pathlib import Path

from edit_matched_cap_intents import read
from export_repair_spec import native_edges
from fit_whole_sleeve_opening import whole_openings
from probe_program_cap_ambiguity import canonical
from resolve_sleeve_from_drape import cad_outputs
from transfer_sleeve_witnesses import cap_edges

from sewable.core.pattern import load_garmentcode


def edit_file(repaired, output, arm_mm, factor):
    if not all(math.isfinite(x) and x > 0 for x in (arm_mm, factor)):
        raise ValueError("Expected positive finite arm length and edit factor")
    src = read(repaired)
    if factor != 1:
        raw = load_garmentcode(src)
        caps = list(cap_edges(canonical(raw)).values())
        if len(caps) != 4:
            raise ValueError("Expected four sleeve-cap interfaces")
        _, fallback = cad_outputs(src, arm_mm, True, factor, "native")
        cut, _ = whole_openings(
            raw, load_garmentcode(fallback), caps, arm_mm, plain=False, factor=factor
        )
        src = native_edges(fallback, cut)[0]
    encoded = json.dumps(src, sort_keys=True, allow_nan=False).encode()
    with output.open("xb") as writer:
        writer.write(encoded)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repaired", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--arm-mm", required=True, type=float)
    p.add_argument("--factor", required=True, type=float)
    a = p.parse_args()
    edit_file(a.repaired, a.output, a.arm_mm, a.factor)
