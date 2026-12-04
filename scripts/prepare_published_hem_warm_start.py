"""Verify published material indices and hold initialization fixed for a cold-drape replication."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import igl
import numpy as np
from edit_matched_cap_intents import read
from inspect_matched_cap_drape_contacts import intersections
from localize_sleeve_damage import digest
from native_drape_continuation import EditedBoxMesh
from prepare_recovered_drapes import record_json
from prepare_released_cap_restart import oriented
from pygarment.meshgen.boxmeshgen import BoxMesh
from register_paired_sleeve_bodies import load_yaml
from scipy.spatial import cKDTree
from test_shared_sleeve_reach_families import save


def dump_mesh(p, x, faces):
    with p.open("x") as f:
        np.savetxt(f, x, fmt="v %.17g %.17g %.17g")
        np.savetxt(f, faces + 1, fmt="f %d %d %d")


def common_cut(source, edited):
    s, t = (p["pattern"] for p in (source, edited))

    def stitches(p):
        return Counter(json.dumps(x, sort_keys=True) for x in p["stitches"])

    if s["panels"].keys() != t["panels"].keys() or stitches(s) != stitches(t):
        raise ValueError("Different panels or oriented sewing addresses")
    result = deepcopy(edited)
    p = result["pattern"]
    p["stitches"] = deepcopy(s["stitches"])
    p["panel_order"] = deepcopy(s["panel_order"])
    for name, part in p["panels"].items():
        for key in ("translation", "rotation"):
            if key in s["panels"][name]:
                part[key] = deepcopy(s["panels"][name][key])
            else:
                part.pop(key, None)
        if (
            part["edges"] != t["panels"][name]["edges"]
            or part["vertices"] != t["panels"][name]["vertices"]
        ):
            raise ValueError("Changed cut shape")
    return result


def run(a):
    p = read(a.cold / "protocol.json")
    if (
        digest(a.roster / "registration.json") != p["registry"]
        or digest(a.config) != p["config"]
    ):
        raise ValueError("Unmatched roster or simulator config")
    c = read(a.roster / "registration.json")["cases"][p["rank"] - 1]
    folder = a.data.joinpath(*c["gid"].split("__"))
    sid = folder.name
    spec = folder / (sid + "_specification.json")
    if digest(spec) != c["spec"]:
        raise ValueError("Original pattern changed")
    resolution = load_yaml(a.config)["sim"]["config"]["resolution_scale"]
    a.out.mkdir(parents=True, exist_ok=True)
    src = read(spec)
    src["pattern"]["panel_order"] = [
        k for k in src["pattern"]["panel_order"] if k is not None
    ]
    ref = a.out / "source"
    with TemporaryDirectory(dir=a.out) as td:
        tmp = Path(td)
        sp = tmp / spec.name
        record_json(sp, src)
        native = BoxMesh(str(sp), resolution)
        native.load()
        x = np.asarray(native.vertices)
        faces = np.asarray(native.faces)
        rest = folder / (sid + "_boxmesh.ply")
        pose = folder / (sid + "_sim.ply")
        y, fy = igl.read_triangle_mesh(str(rest))
        z, fz = igl.read_triangle_mesh(str(pose))
        if y.shape != z.shape or not np.array_equal(fy, fz):
            raise ValueError("Published meshes differ in material indexing")
        _, keep, inv = np.unique(
            np.c_[y, z], axis=0, return_index=True, return_inverse=True
        )
        dist, ids = cKDTree(x).query(y[keep], k=2)
        nearest = ids[:, 0]
        metrics = {
            "cold": digest(a.cold / "protocol.json"),
            "config": p["config"],
            "source": c["spec"],
            "release_rest": digest(rest),
            "release_pose": digest(pose),
            "native_vertices": len(x),
            "welded_release_vertices": len(keep),
            "unique_matches": len(set(nearest)),
            "max_rest_mm": float(dist[:, 0].max() * 10),
            "min_second_mm": float(dist[:, 1].min() * 10),
            "orientation_match": bool(
                np.array_equal(oriented(nearest[inv.ravel()[fy]]), oriented(faces))
            ),
        }
        ok = (
            len(keep) == len(x) == len(set(nearest))
            and metrics["max_rest_mm"] <= 0.01 < metrics["min_second_mm"]
            and metrics["orientation_match"]
        )
        record_json(a.out / "registration.json", {**metrics, "verified": bool(ok)})
        if not ok:
            return
        dest = np.empty_like(x)
        dest[nearest] = z[keep]
        if intersections(dest, faces)["triangle_pairs"]:
            raise ValueError("Published starting pose contains intersections")
        if not ref.exists():
            out = tmp / "source"
            out.mkdir()
            record_json(out / sp.name, src)
            dump_mesh(out / (sid + "_boxmesh.obj"), x, faces)
            dump_mesh(out / (sid + "_sim.obj"), dest, faces)
            out.rename(ref)
    rows = []
    for name, cut_hash in p["cuts"].items():
        src_cut = a.cold / name / spec.name
        if digest(src_cut) != cut_hash:
            raise ValueError("Changed native target or candidate")
        d = a.out / name
        d.mkdir(exist_ok=True)
        sp = d / spec.name
        try:
            record_json(sp, common_cut(src, read(src_cut)))
            candidate = EditedBoxMesh(sp, resolution, ref / spec.name)
            candidate.load()
            candidate.verify(ref / (sid + "_boxmesh.obj"), ref / (sid + "_sim.obj"))
            rows.append(
                {
                    "method": name,
                    "available": 1,
                    "reason": "",
                    "panels_remapped": len(candidate.panel_quality),
                    "cut": digest(sp),
                }
            )
        except ValueError as ex:
            rows.append(
                {
                    "method": name,
                    "available": 0,
                    "reason": str(ex),
                    "panels_remapped": None,
                    "cut": None,
                }
            )
    save(a.out / "cuts.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "roster", "cold", "config", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
