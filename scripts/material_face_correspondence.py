"""Register native sleeve triangle labels to the archived material mesh."""

from itertools import product

import numpy as np
from scipy.spatial import cKDTree
from rank_sleeve_repairs_by_material_area import NAMES
from test_transverse_sleeve_tape import panel_registration


def reference_labels(mesh, rest, pose, areas, expected=None):
    y, fy = rest
    z, fz = pose
    if y.shape != z.shape or not np.array_equal(fy, fz):
        raise ValueError("Different released material connectivity")
    face_ids = {tuple(sorted(f)): i for i, f in enumerate(fy)}
    if len(face_ids) != len(fy):
        raise ValueError("Duplicate released triangle")
    surface = (cKDTree(10 * y), 10 * z, face_ids.keys())
    labels = np.full(len(fy), -1)
    for j, name in enumerate(NAMES):
        faces, hits, _, _, _ = panel_registration(mesh, surface, name)
        owned = set()
        for face in faces:
            candidates = {
                face_ids[k]
                for ids in product(*(hits[i] for i in face))
                if (k := tuple(sorted(ids))) in face_ids
            }
            if len(candidates) != 1:
                raise ValueError("Ambiguous material face correspondence")
            idx = candidates.pop()
            if idx in owned or labels[idx] != -1:
                raise ValueError("Overlapping material face")
            owned.add(idx)
        selected = np.asarray(sorted(owned), dtype=int)
        labels[selected] = j
        if expected is not None and not np.isclose(
            areas[selected].sum(), expected[j], rtol=1e-8, atol=1e-4
        ):
            raise ValueError("Reference area differs from registered source")
    return labels
