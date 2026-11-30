"""Localize triangle intersections in the saved native OBJ independently of solver contact counts."""

import argparse
from collections import Counter
from pathlib import Path

import igl
import numpy as np
from igl.copyleft.cgal import remesh_self_intersections

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save


def inspect(record):
    drape = read(record)["drape"]
    mesh = Path(drape["final_mesh"])
    labels = mesh.with_name(mesh.stem.removesuffix("_sim")+"_sim_segmentation.txt").read_text().splitlines()
    vertices, faces = igl.read_triangle_mesh(str(mesh))
    if len(labels) != len(vertices):
        raise ValueError("Vertex labels differ from OBJ geometry indexing")
    _, _, pairs, _, _ = remesh_self_intersections(vertices,faces,detect_only=True)
    groups = Counter()
    def panel(face):
        names = {labels[i] for i in faces[face] if not labels[i].startswith("stitch_")}
        return names.pop() if len(names)==1 else "unresolved"
    for a,b in pairs:
        groups[" / ".join(sorted((panel(a),panel(b))))] += 1
    skirt = np.array([label.startswith("skirt_") for label in labels])
    skirt_faces = faces[skirt[faces].any(axis=1)]
    vertical_gap = None
    if len(pairs) and len(skirt_faces):
        # The native OBJ coordinates are in cm. Compare whole suspect triangles, not centroids.
        vertical_gap = 10 * float(vertices[faces[pairs].ravel(),1].min()-vertices[skirt_faces.ravel(),1].max())
    return {"mesh": digest(mesh), "native_self_count": drape["self_collisions"],
            "native_body_count": drape["body_collisions"], "triangle_pairs": len(pairs), "by_panel": dict(groups),
            "gap_above_skirt_labelled_faces_mm": vertical_gap}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    save(args.out, {"source": digest(Path(__file__)), "results": {str(path):inspect(path) for path in args.records}})
