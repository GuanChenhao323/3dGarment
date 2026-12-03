"""Map a released drape onto verified native material indices for a controlled restart."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import igl
import numpy as np
from edit_matched_cap_intents import read
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from scipy.spatial import cKDTree


def oriented(faces):
    offset = faces.argmin(axis=1)
    faces = np.take_along_axis(faces, (offset[:, None] + np.arange(3)) % 3, axis=1)
    return faces[np.lexsort((faces[:, 2], faces[:, 1], faces[:, 0]))]


def prepare(data, roster, drapes, out):
    protocol = read(drapes / "protocol.json")
    registry = roster / "registration.json"
    if digest(registry) != protocol["registry"]:
        raise ValueError("Registry mismatch")
    case = read(registry)["cases"][protocol["rank"] - 1]
    folder = data.joinpath(*case["gid"].split("__"))
    sid = folder.name
    start = drapes / "source" / "0"
    pose = Path(read(start / "drape.json")["final_mesh"])
    if digest(pose) != read(start / "registered.json")[
        "mesh"
    ] or not pose.resolve().is_relative_to(start.resolve()):
        raise ValueError("Unregistered native pose")
    box = pose.with_name(sid + "_boxmesh.obj")
    (spec,) = (drapes / "source").glob("*_specification.json")
    if digest(spec) != protocol["cuts"]["source"]:
        raise ValueError("Source cut changed")
    rrest = folder / (sid + "_boxmesh.ply")
    rpose = folder / (sid + "_sim.ply")
    if digest(rpose) != protocol["reference_surface"]:
        raise ValueError("Published target changed")
    a, af = igl.read_triangle_mesh(str(rrest))
    b, bf = igl.read_triangle_mesh(str(rpose))
    if not np.array_equal(af, bf) or a.shape != b.shape:
        raise ValueError("Release mesh lost connectivity")
    _, keep, inverse = np.unique(
        np.column_stack((a, b)), axis=0, return_index=True, return_inverse=True
    )
    native, faces = igl.read_triangle_mesh(str(box))
    cold, cf = igl.read_triangle_mesh(str(pose))
    if not np.array_equal(faces, cf) or cold.shape != native.shape:
        raise ValueError("Native mesh lost connectivity")
    dist, ids = cKDTree(native).query(a[keep], k=2)
    nearest = ids[:, 0]
    if (
        len(keep) != len(native)
        or len(set(nearest)) != len(native)
        or dist[:, 0].max() * 10 > 0.01
        or dist[:, 1].min() * 10 <= 0.01
    ):
        raise ValueError("Rest positions do not determine a unique map within 0.01 mm")
    if not np.array_equal(oriented(nearest[inverse[af]]), oriented(faces)):
        raise ValueError("Oriented material triangulations differ")
    dest = np.empty_like(native)
    dest[nearest] = b[keep]
    cross = intersections(dest, faces)["triangle_pairs"]
    if cross:
        raise ValueError("Expected a collision-free published starting mesh")
    delta = np.linalg.norm(dest - cold, axis=1) * 10
    labels = pose.with_name(sid + "_sim_segmentation.txt").read_text().splitlines()
    if len(labels) != len(delta):
        raise ValueError("Segmentation indexing changed")
    sleeves = np.array(["sleeve" in x for x in labels])
    report = {
        "vertices": len(native),
        "oriented_faces": len(faces),
        "max_rest_mm": dist[:, 0].max() * 10,
        "min_runner_up_mm": dist[:, 1].min() * 10,
        "published_contacts": cross,
        "median_displacement_mm": np.median(delta),
        "p95_displacement_mm": np.quantile(delta, 0.95),
        "sleeve_vertices": int(sleeves.sum()),
        "sleeve_median_displacement_mm": np.median(delta[sleeves]),
        "sleeve_p95_displacement_mm": np.quantile(delta[sleeves], 0.95),
        "registry": digest(registry),
        "release_rest": digest(rrest),
        "release_pose": digest(rpose),
        "native_rest": digest(box),
        "native_pose": digest(pose),
    }
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent) as tmp:
        result = Path(tmp) / "result"
        result.mkdir()
        (result / (sid + "_boxmesh.obj")).symlink_to(box.resolve())
        (result / (sid + "_specification.json")).symlink_to(spec.resolve())
        obj = result / (sid + "_sim.obj")
        with obj.open("x") as stream:
            np.savetxt(stream, dest, fmt="v %.17g %.17g %.17g")
            np.savetxt(stream, faces + 1, fmt="f %d %d %d")
        check, checkfaces = igl.read_triangle_mesh(str(obj))
        if (
            not np.array_equal(checkfaces, faces)
            or np.abs(check - dest).max() * 10 > 1e-5
        ):
            raise ValueError("Restart failed round-trip")
        report["restart_mesh"] = digest(obj)
        (result / "metrics.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
        result.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "roster", "drapes", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    prepare(a.data, a.roster, a.drapes, a.out)
