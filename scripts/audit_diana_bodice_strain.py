"""Measure the metric change from each native paper triangle to its draped triangle."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from drape_diana_bodice import assemble


def weighted_quantile(x, area, q):
    order = np.argsort(x)
    idx = np.searchsorted(np.cumsum(area[order]), q * np.sum(area))
    return float(x[order[idx]])


def measures(mesh, points, width=33, axial=24):
    faces = mesh.faces
    flat = mesh.rest_2d[faces]
    basis = (flat[:, 1:] - flat[:, :1]).transpose(0, 2, 1)
    area = np.abs(np.linalg.det(basis)) / 2
    if np.any(area <= 0):
        raise ValueError("degenerate paper triangle")
    xyz = points[faces]
    deformation = (xyz[:, 1:] - xyz[:, :1]).transpose(0, 2, 1) @ np.linalg.inv(basis)
    stretch = np.linalg.svd(deformation, compute_uv=False)
    axis_lengths = np.linalg.norm(deformation, axis=1)
    cos_angle = np.sum(deformation[:, :, 0] * deformation[:, :, 1], axis=1) / np.maximum(
        np.prod(axis_lengths, axis=1), 1e-15)
    shear_degrees = np.degrees(np.abs(np.arcsin(np.clip(cos_angle, -1, 1))))
    sleeve = mesh.face_panel >= 2
    # Local sleeve row increases from the registered cap to the cuff on both arms.
    first = np.flatnonzero(mesh.vertex_panel == 2)[0]
    rows = ((faces - first) % (width * (axial + 1))) // width
    upper = sleeve & (rows.max(axis=1) <= axial // 4)
    for region,mask in (("bodice",~sleeve),("upper_sleeve",upper),("lower_sleeve",sleeve & ~upper)):
        w = area[mask]
        hi,lo = stretch[mask].T
        yield dict(region=region, p95_max_stretch=weighted_quantile(hi,w,.95),
                   p05_min_stretch=weighted_quantile(lo,w,.05),
                   p95_axis_x=weighted_quantile(axis_lengths[mask,0],w,.95),
                   p95_axis_y=weighted_quantile(axis_lengths[mask,1],w,.95),
                   p95_shear_degrees=weighted_quantile(shear_degrees[mask],w,.95),
                   stretched_area=float(w[hi > 1.1].sum() / w.sum()),
                   compressed_area=float(w[lo < .9].sum() / w.sum()))


def audit(root):
    factory, _, _, _ = assemble(json.loads((root / "input.json").read_text()), 1)
    for path in sorted((root / "free-ccd-local").glob("*.npz")):
        name, seed = path.stem.rsplit("-", 1)
        mesh = factory(name)
        for folder,key in (("free-closed","xyz"),("free-ccd-local","xyz"),("free-ccd-local","late_xyz")):
            with np.load(root / folder / path.name) as record:
                for row in measures(mesh, record[key]):
                    yield dict(body=root.name, design=name, seed=seed, method=folder, endpoint=key, **row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    rows = list(audit(p.parse_args().root))
    if rows:
        w = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
