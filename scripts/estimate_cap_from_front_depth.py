"""Estimate continuous sleeve fullness from one calibrated 5 mm front depth map."""

import argparse
import csv
import os
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import trimesh
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from PIL import Image
from score_cap_local_luminance import calibrated_scene, region
from score_cap_local_surfaces import case_geometry
from score_continuous_fullness_edits import editing_functions, grade_tasks
from test_cap_ratio_library import interval_choices
from test_repeat_invariant_fullness import observations


def render(scene, renderer, material, body, mesh, original=None):
    import pyrender

    vertices, faces = mesh
    cloth = trimesh.Trimesh(vertices=vertices / 1000, faces=faces, process=False)
    node = scene.add(pyrender.Mesh.from_trimesh(cloth, material=material))
    try:
        _, depth = renderer.render(scene)
    finally:
        scene.remove_node(node)
    visible = (depth > 0) & ((body == 0) | (depth < body - 1e-5))
    if original:
        path, sha = original
        with Image.open(path) as image:
            if digest(path) != sha or not np.array_equal(
                visible, np.asarray(image, dtype=bool)
            ):
                raise ValueError("Registered garment visibility changed")
    return visible, 5 * np.rint(depth * 1000 / 5)


def evaluate(a, gid, view, rasterize, matrix, proj, width):
    meshes, _, sites, _, _ = case_geometry(a, gid, view)
    execute, target, _ = editing_functions(a, gid)
    grade = lru_cache(None)(partial(grade_tasks, execute, target))
    sid = gid.split("__")[-1]

    def registered(key):
        return a.root / "images" / sid / (key + "_visible.png"), view["renders"][key][
            "mask"
        ]

    ends = ("repair0", "keep0", "repair1", "keep1")
    candidates = {k: rasterize(meshes[k], registered(k)) for k in ends}
    common = np.logical_and.reduce([mask for mask, _ in candidates.values()])
    sleeve = region(np.concatenate([sites[k] for k in ends]), width, matrix, proj, 50)
    for truth, index, mesh in observations(
        a, gid, meshes, (1.0, 1.05, 1.10, 1.15, 1.20)
    ):
        check = None
        if truth in (1.0, 1.2):
            check = registered(("plain" if truth == 1.0 else "gather") + str(index))
        visible, image = rasterize(mesh, check)
        for name, mask in (
            ("whole", common & visible),
            ("sleeves", common & visible & sleeve),
        ):
            count = int(mask.sum())
            choices = [("mean", None), ("cross", None)]
            if count:
                fields = [
                    {
                        r: candidates[arm + str(i)][1][mask].astype(float)
                        for r, arm in ((1.0, "repair"), (1.2, "keep"))
                    }
                    for i in range(2)
                ]
                choices = interval_choices(
                    image[mask].astype(float), *fields, (1.0, 1.2)
                )
            for method, choice in choices:
                result = grade(choice, truth)
                yield {
                    "ratio": truth,
                    "repeat": index,
                    "region": name,
                    "method": method,
                    "pixels": count,
                    "choice": choice,
                    "repair": int(result.get("repair", {}).get("pass", False)),
                    "edit": int(result.get("edit", {}).get("pass", False)),
                    "joint": int(result["joint"]),
                }


def run(a):
    if os.environ.get("PYOPENGL_PLATFORM") != "osmesa":
        raise ValueError("Expected CPU rendering")
    import pyrender
    from OpenGL import GL

    a.references, a.candidates = a.root / "references", a.root / "candidates"
    a.infer_joins = True
    cam = read(a.root / "images/protocol.json")
    roster = a.root / "images/summary.json"
    if any(
        cam[k] != digest(p)
        for k, p in (
            ("body", a.body),
            ("config", a.config),
            ("reference", a.references / "summary.json"),
            ("candidate", a.candidates / "summary.json"),
        )
    ):
        raise ValueError("Unexpected camera registration")
    views = read(roster)
    w, h = cam["resolution"]
    if w != h or cam["yaw_degrees"] != 0:
        raise ValueError("Expected square calibrated front camera")
    scene, matrix, proj = calibrated_scene(a.body, a.config, 0)
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    renderer = pyrender.OffscreenRenderer(w, h)
    try:
        if GL.glGetString(GL.GL_RENDERER).decode() != cam["backend"]:
            raise ValueError("Changed software renderer")
        _, body = renderer.render(scene)
        material = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=(0.72, 0.72, 0.72, 1),
            metallicFactor=0.0,
            roughnessFactor=0.9,
            doubleSided=True,
        )
        rasterize = partial(render, scene, renderer, material, body)
        seen = set()
        for cohort, folder in (
            ("original", "field_interior_replay"),
            ("replication", "midpoint_replication/fields"),
        ):
            a.fields = a.root / folder
            protocol = read(a.fields / "protocol.json")
            ids = protocol["cases"]
            if (
                protocol["images"] != digest(roster)
                or len(set(ids)) != 4
                or seen.intersection(ids)
            ):
                raise ValueError("Changed design roster")
            seen.update(ids)
            for rank, gid in enumerate(ids, 1):
                for r in evaluate(a, gid, views[gid], rasterize, matrix, proj, w):
                    yield {"cohort": cohort, "design": rank, **r}
    finally:
        renderer.delete()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dataset", "config", "texture", "body", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    rows = list(run(a))
    if len(rows) != 320:
        raise ValueError("Incomplete two-cohort front-depth study")
    with a.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
