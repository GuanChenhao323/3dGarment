"""Build verified native test receipts, then apply decoded moves to the received CAD."""

from copy import deepcopy
import json

import numpy as np
from check_native_edit_alternatives import frozen_geometry
from export_repair_spec import native_edges
from score_repair_geometry import samples
from sewable.core.pattern import load_garmentcode
from sewable.gen.data import perturb_pattern
from sewable.gen.schema import geometry_text


def changed_geometry(spec, pattern):
    encoded, error = native_edges(spec, pattern)
    out = deepcopy(spec)
    for name, updated in encoded["pattern"]["panels"].items():
        dest = out["pattern"]["panels"][name]
        old, new = np.asarray(dest["vertices"]), np.asarray(updated["vertices"])
        changed = set(np.flatnonzero(np.linalg.norm(old - new, axis=1) > 1e-10))
        for i in changed:
            dest["vertices"][i] = updated["vertices"][i]
        for i, row in enumerate(updated["edges"]):
            if changed.intersection(row["endpoints"]):
                dest["edges"][i] = row
    error = max(error, float(np.linalg.norm(samples(load_garmentcode(out)) - samples(pattern), axis=1).max()))
    if error > 1e-5:
        raise ValueError("Native edit changed unselected geometry during export")
    return out, error


def test_receipt(spec, clean_record, sparse_record):
    pristine = load_garmentcode(spec)
    raw, audit = perturb_pattern(pristine, sparse_record["meta"]["perturb_geometry"], sparse_record["id"])
    if audit["seam_errors"] != sparse_record["meta"]["perturb_geometry"]["seam_errors"]:
        raise ValueError("Native fixture replay differs from archived injection")
    for pat, row in ((pristine, clean_record), (raw, sparse_record)):
        encoded = json.loads(geometry_text(pat, stitch_lengths=True, include_roles=False))
        saved = json.loads(row["geometry_text"])
        if any(encoded[k] != saved[k] for k in ("panels", "stitches")):
            raise ValueError("Native fixture does not reproduce frozen model input")
    return changed_geometry(spec, raw)[0]


def apply_moves(receipt, observed, corrected):
    high = frozen_geometry(load_garmentcode(receipt), observed)
    for name, panel in high.panels.items():
        delta = corrected.panels[name].vertices - observed.panels[name].vertices
        if np.any(delta):
            panel.vertices += delta
            panel.sync_edges()
    return changed_geometry(receipt, high)
