"""Infer continuous sleeve fullness from the measured area of a segmented draped panel."""

import argparse
import csv
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from test_transverse_sleeve_tape import (
    PANEL,
    BoxMesh,
    infer,
    panel_registration,
    read,
    registered_patch,
    release_surface,
    released_task,
    releases,
    resolution,
)


def area(xyz, faces):
    points = np.asarray(xyz, dtype=float)
    if points.shape[1] == 2:
        points = np.column_stack((points, np.zeros(len(points))))
    tri = points[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    value = 0.5 * np.linalg.norm(normals, axis=1).sum()
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Invalid total triangle area")
    return float(value)


def mesh_from(source, temp, sid, scale):
    temp.mkdir()
    path = temp / (sid + "_specification.json")
    shutil.copyfile(source, path)
    mesh = BoxMesh(str(path), scale)
    mesh.load()
    return mesh


def flat_area(mesh):
    panel = mesh.panels[PANEL]
    return area(10 * np.asarray(panel.panel_vertices), np.asarray(panel.panel_faces))


def evaluate(gid, folder, rank, truth, temp):
    sid = folder.name
    _, repair, grade = released_task(gid, folder, truth, temp)
    scale = resolution(folder.parent)
    original = mesh_from(
        folder / (sid + "_specification.json"), temp / "original", sid, scale
    )
    faces, hits, _, final, archive = panel_registration(
        original, release_surface(folder, sid)
    )
    patch, missing = registered_patch(faces, hits, final, archive)
    endpoints = [
        flat_area(mesh_from(repair(r), temp / str(r), sid, scale)) for r in (1.0, 1.2)
    ]
    reference = flat_area(original)
    draped = None if patch is None else area(patch, faces)
    for source, value in (("archived_flat", reference), ("segmented_drape", draped)):
        choice = infer(value, *endpoints)
        first, second = grade(choice)
        yield dict(
            rank=rank,
            ratio=truth,
            source=source,
            low_mm2=endpoints[0],
            high_mm2=endpoints[1],
            reading_mm2=value,
            choice=choice,
            repair=first,
            edit=second,
            joint=first * second,
            supplied_joint=int(all(grade(truth))),
            keep_joint=int(all(grade(1.2))),
            missing=missing if source == "segmented_drape" else "",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("registry", "dataset", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    result = []
    for rank, gid, folder, truth, _ in releases(read(a.registry), a.dataset):
        with TemporaryDirectory(dir=a.output.parent) as temp:
            result.extend(evaluate(gid, folder, rank, truth, Path(temp)))
    with a.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, result[0])
        writer.writeheader()
        writer.writerows(result)
