"""Check marked sewing correspondence on curved garment seams and both native stitch orientations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def verify(mesh, index, marks):
    seam = mesh.stitches[index]
    a = mesh.panels[seam.panel_1]
    b = mesh.panels[seam.panel_2]
    left, right = a.edges[seam.edge_1], b.edges[seam.edge_2]
    ix, iy = mesh._swap_stitch_ranges(seam)
    x = np.asarray(a.panel_vertices)[ix]
    y = np.asarray(b.panel_vertices)[iy]
    global_left = [mesh.verts_loc_glob[seam.panel_1, i] for i in ix]
    global_right = [mesh.verts_loc_glob[seam.panel_2, i] for i in iy]
    if global_left != global_right:
        raise ValueError("Correspondence is not a shared sewn vertex")
    rows = []
    for u, v in marks:
        native_u = 1 - u if seam.swap else u
        p = left.curve.point(left.curve.ilength(native_u * left.curve.length()))
        q = right.curve.point(right.curve.ilength(v * right.curve.length()))
        dx = np.linalg.norm(x - [p.real, p.imag], axis=1)
        dy = np.linalg.norm(y - [q.real, q.imag], axis=1)
        i = int(np.argmin(np.maximum(dx, dy)))
        rows.append(
            {
                "fraction_pair": [u, v],
                "left_error_mm": float(10 * dx[i]),
                "right_error_mm": float(10 * dy[i]),
            }
        )
    return rows


def main():
    from native_seam_registration import RegisteredBoxMesh
    from pygarment.meshgen.boxmeshgen import BoxMesh

    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("ids", "dataset", "out"):
        ap.add_argument("--" + arg, type=Path, required=True)
    a = ap.parse_args()
    # Take the first example for each requested shape/orientation in the pre-existing roster.
    needed = {"cubic_opposite", "quadratic_opposite", "circle_opposite", "curved_same"}
    cases = []
    marks = [[0.19, 0.29], [0.73, 0.81]]
    for gid in a.ids.read_text().splitlines():
        if not needed:
            break
        batch, body, sid = gid.split("__")
        spec = a.dataset / batch / body / sid / (sid + "_specification.json")
        source = spec.read_bytes()
        pat = json.loads(source)["pattern"]
        targets = {}
        labels = {}
        for idx, st in enumerate(pat["stitches"]):
            opposite = not (len(st) == 3 and st[2] == "right_wrong")
            for ref in st[:2]:
                c = pat["panels"][ref["panel"]]["edges"][ref["edge"]].get("curvature")
                if not c:
                    continue
                curve = c["type"] if isinstance(c, dict) else "quadratic"
                label = curve + "_opposite" if opposite else "curved_same"
                if label in needed:
                    needed.remove(label)
                    targets[idx] = marks
                    labels.setdefault(idx, []).append(label)
        if not targets:
            continue
        if json.loads(source)["properties"]["units_in_meter"] != 100:
            raise ValueError("Expected centimetre-native geometry")
        raw = BoxMesh(str(spec), 1)
        marked = RegisteredBoxMesh(str(spec), 1, targets)
        raw.load()
        marked.load()
        if len(raw.stitches) != len(marked.stitches):
            raise ValueError("Registration changed the stitch topology")
        for i, (s, t) in enumerate(zip(raw.stitches, marked.stitches, strict=True)):
            if (s.panel_1, s.edge_1, s.panel_2, s.edge_2, s.swap) != (
                t.panel_1,
                t.edge_1,
                t.panel_2,
                t.edge_2,
                t.swap,
            ):
                raise ValueError("Unexpected native seam remapping")
            if i not in targets and s.n_verts != t.n_verts:
                raise ValueError("An unmarked seam changed its stitch discretization")
        for idx in targets:
            fixed = verify(marked, idx, marks)
            if any(max(p["left_error_mm"], p["right_error_mm"]) > 1e-5 for p in fixed):
                raise ValueError(
                    "Declared marks missing from native material correspondence"
                )
            cases.append(
                {
                    "id": gid,
                    "native_stitch": idx,
                    "curves": labels[idx],
                    "spec_sha256": hashlib.sha256(source).hexdigest(),
                    "original": verify(raw, idx, marks),
                    "registered": fixed,
                }
            )
    if needed:
        raise ValueError(f"Missing curve/orientation combinations: {needed}")
    with a.out.open("x") as out:
        json.dump({"cases": cases}, out, indent=2)


if __name__ == "__main__":
    main()
