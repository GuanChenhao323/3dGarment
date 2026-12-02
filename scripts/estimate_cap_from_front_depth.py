"""Estimate continuous sleeve fullness from one calibrated 5 mm front depth map."""

import argparse
import csv
import os
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import trimesh
from compare_drape_surfaces import read_surface
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec, registered_spec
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


def between_levels(a, gid):
    sid = gid.split("__")[-1]
    for ratio in (1.075, 1.125):
        folder = a.off_grid / sid / f"{ratio:.3f}"
        cut = folder / (sid + "_specification.json")
        registered_spec(
            cut, native_spec(gid, a.dataset.joinpath(*gid.split("__")), ratio)
        )
        for i in range(2):
            result = read(folder / str(i) / "result.json")
            stamp = {
                "cut": digest(cut),
                "config": digest(a.config),
                "texture": digest(a.texture),
                "repeat": i,
            }
            if result["protocol"] != stamp:
                raise ValueError(
                    "Off-grid target differs from its registered simulator input"
                )
            mesh = (
                None
                if result.get("failure")
                else read_surface(Path(result["drape"]["final_mesh"]), 10)
            )
            yield ratio, i, mesh


def select_on_pixels(x, fields, mask):
    if not mask.any():
        return None
    masked = [{r: v[mask] for r, v in rep.items()} for rep in fields]
    return dict(interval_choices(x[mask], *masked, (1.0, 1.2)))["cross"]


def reliability_choices(x, fields, left):
    """Estimate from all sleeve pixels and compare support in the two image halves."""
    empty = {"left": None, "right": None, "side_gap": None, "relative_residual": None}
    if not len(x):
        return [(name, None, empty) for name in ("cross", "weighted_cross")]
    lo, hi = 1.0, 1.2
    a, b = fields
    variance = ((a[lo] - b[lo]) ** 2 + (a[hi] - b[hi]) ** 2) / 4
    out = []
    for name, scale in (
        ("cross", np.ones_like(x)),
        ("weighted_cross", 5 / np.sqrt(25 + variance)),
    ):
        z = scale * x
        reps = [{r: scale * v for r, v in rep.items()} for rep in fields]

        selected = select_on_pixels(z, reps, np.ones(len(x), dtype=bool))
        sides = [select_on_pixels(z, reps, s) for s in (left, ~left)]
        info = dict(empty, left=sides[0], right=sides[1])
        if None not in sides:
            info["side_gap"] = abs(sides[0] - sides[1])
        if selected is not None:
            t = (selected - lo) / (hi - lo)
            low, high = ((a[r] + b[r]) / 2 for r in (lo, hi))
            change = high - low
            energy = np.sum((scale * change) ** 2)
            if energy > 0:
                info["relative_residual"] = float(
                    np.sqrt(np.sum((scale * (x - low - t * change)) ** 2) / energy)
                )
        out.append((name, selected, info))
    return out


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
    targets = (
        between_levels(a, gid)
        if a.off_grid
        else observations(a, gid, meshes, (1.0, 1.05, 1.1, 1.15, 1.2))
    )
    for truth, index, mesh in targets:
        check = None
        if truth in (1.0, 1.2):
            check = registered(("plain" if truth == 1.0 else "gather") + str(index))
        visible, image = (False, None) if mesh is None else rasterize(mesh, check)
        for name, mask in (
            ("whole", common & visible),
            ("sleeves", common & visible & sleeve),
        ):
            if a.sleeve_reliability and name != "sleeves":
                continue
            count = int(mask.sum())
            choices = [("mean", None, {}), ("cross", None, {})]
            fields = []
            x = np.empty(0)
            if count:
                fields = [
                    {
                        r: candidates[arm + str(i)][1][mask].astype(float)
                        for r, arm in ((1.0, "repair"), (1.2, "keep"))
                    }
                    for i in range(2)
                ]
                x = image[mask].astype(float)
                if not a.sleeve_reliability:
                    choices = [
                        (m, v, {}) for m, v in interval_choices(x, *fields, (1.0, 1.2))
                    ]
            if a.sleeve_reliability:
                choices = reliability_choices(
                    x, fields, np.nonzero(mask)[1] < width / 2
                )
            for method, choice, extra in choices:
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
                    **extra,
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
            if a.off_grid:
                if cohort == "original":
                    continue
                ids = ids[:2]
                pilot = read(a.off_grid / "protocol.json")
                if (
                    pilot["cases"] != ids
                    or pilot["ratios"] != [1.075, 1.125]
                    or pilot["starts"] != 2
                    or pilot["configuration"] != cam["config"]
                    or pilot["texture"] != digest(a.texture)
                ):
                    raise ValueError("Different off-grid experiment")
            for rank, gid in enumerate(ids, 1):
                for r in evaluate(a, gid, views[gid], rasterize, matrix, proj, w):
                    yield {"cohort": cohort, "design": rank, **r}
    finally:
        renderer.delete()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dataset", "config", "texture", "body", "output"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--off-grid", type=Path, help="Completed independent two-ratio pilot"
    )
    p.add_argument(
        "--sleeve-reliability",
        action="store_true",
        help="Compare image halves and repeat-weighted sleeve estimates",
    )
    a = p.parse_args()
    rows = list(run(a))
    expected = (32 if a.off_grid else 320) // (2 if a.sleeve_reliability else 1)
    if len(rows) != expected:
        raise ValueError("Incomplete front-depth study")
    with a.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
