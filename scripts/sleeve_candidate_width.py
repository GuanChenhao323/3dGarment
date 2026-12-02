"""Intrinsic widths of a native flat right-front sleeve at fractional seam stations."""

import json
import shutil

import numpy as np
from pygarment.meshgen.boxmeshgen import BoxMesh
from restore_marked_sleeve_curves import cap_refs
from sewable.core.pattern import load_garmentcode
from sleeve_surface_distance import distance, station_edges

PANEL = "right_sleeve_f"


def raw_cap(actual):
    n = cap_refs(actual)[PANEL][1]
    return (
        len(actual.panels[PANEL].edges) - 1 - n
        if actual.panels[PANEL].meta.get("reversed")
        else n
    )


def candidate_geodesics(src, tmp, sid, res, fractions):
    tmp.mkdir()
    dest = tmp / (sid + "_specification.json")
    shutil.copyfile(src, dest)
    pat = load_garmentcode(json.loads(src.read_bytes()))
    mesh = BoxMesh(str(dest), res)
    mesh.load()
    panel = mesh.panels[PANEL]
    edges = station_edges(panel, raw_cap(pat))
    return {
        f: distance(
            np.asarray(panel.panel_vertices) * 10,
            np.asarray(panel.panel_faces),
            edges,
            f,
        )[0]
        for f in fractions
    }
