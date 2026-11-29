"""Choose a sleeve repair from 2,000 back-projected depth pixels of a single view."""

import argparse
import hashlib
import os
from collections import Counter
from pathlib import Path

import igl
import numpy as np
import trimesh
from compare_drape_surfaces import read_surface
from localize_sleeve_damage import digest
from PIL import Image
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read
from scipy.spatial import cKDTree
from score_cap_local_luminance import calibrated_scene
from score_cap_local_surfaces import cap_sites, changed_stitches


def backproject(ids, depths, shape, matrix, proj):
    h, w = shape
    y, x = np.unravel_index(ids, shape)
    uv = np.column_stack((2 * (x + 0.5) / w - 1, 1 - 2 * (y + 0.5) / h))
    clip = np.column_stack(
        (uv * depths[:, None], proj[2, 3] - proj[2, 2] * depths, depths)
    )
    world = clip @ np.linalg.inv(matrix).T
    world = world[:, :3] / world[:, 3, None]
    replay = np.column_stack((world, np.ones(len(world)))) @ matrix.T
    if not np.allclose(replay[:, :2] / replay[:, 3, None], uv, atol=1e-9, rtol=0):
        raise ValueError(
            "Back-projected pixel does not return to the registered camera"
        )
    return world * 1000


def distances(points, mesh):
    sq, _, _ = igl.point_mesh_squared_distance(points, *mesh)
    return np.sqrt(np.maximum(sq, 0))


def decision(margin):
    return None if margin is None or margin == 0 else int(margin > 0)


def score_case(a, camera, gid, item, pixel_control):
    scene, renderer, cloth, body_depth, body_mesh, matrix, proj = camera
    import pyrender

    sid = gid.split("__")[-1]
    name = sid + "_specification.json"
    chosen = changed_stitches(
        *(a.candidates / sid / arm / name for arm in ("keep", "repair"))
    )
    meshes, sites, qa, rows = {}, {}, {}, {}
    for k in (
        "keep0",
        "repair0",
        "keep1",
        "repair1",
        "plain0",
        "plain1",
        "gather0",
        "gather1",
    ):
        arm = k[:-1]
        candidate = arm in ("keep", "repair")
        folder = (a.candidates if candidate else a.references) / sid / arm
        rec = read(folder / k[-1] / "result.json")
        if rec["protocol"]["id"] != gid or rec["protocol"]["repeat"] != int(k[-1]):
            raise ValueError("Unexpected garment or repeat")
        if rec.get("failure"):
            continue
        mesh = Path(rec["drape"]["final_mesh"])
        if digest(mesh) != item["renders"][k]["mesh"]:
            raise ValueError("Different registered mesh")
        geom = read_surface(mesh, 10)
        if candidate:
            spec = folder / name
            if digest(spec) != rec["protocol"]["spec_sha256"]:
                raise ValueError("Different registered candidate")
            if chosen:
                sites[k] = cap_sites(mesh, sid, spec, chosen)[0]
            meshes[k] = geom
            continue
        v, f = geom
        node = scene.add(
            pyrender.Mesh.from_trimesh(
                trimesh.Trimesh(vertices=v / 1000, faces=f, process=False),
                material=cloth,
            )
        )
        try:
            _, depth = renderer.render(scene)
        finally:
            scene.remove_node(node)
        visible = (depth > 0) & ((body_depth == 0) | (depth < body_depth - 1e-5))
        mask_file = a.images / sid / (k + "_visible.png")
        if digest(mask_file) != item["renders"][k]["mask"]:
            raise ValueError("Different reference mask")
        with Image.open(mask_file) as im:
            if not np.array_equal(visible, np.asarray(im, dtype=bool)):
                raise ValueError("Calibrated cloth visibility did not replay")
        for mode, mask in (("cloth", visible), ("person", depth > 0)):
            eligible = np.flatnonzero(mask)
            seed = int.from_bytes(
                hashlib.sha256((gid + "/" + k + "/" + mode).encode()).digest()[:4],
                "big",
            )
            indices = np.random.default_rng(seed).choice(
                eligible, min(2000, len(eligible)), replace=False
            )
            d = depth.flat[indices].astype(float)
            for q in (0, 5):
                measured = d if q == 0 else np.rint(d * 1000 / q) * q / 1000
                points = backproject(indices, measured, depth.shape, matrix, proj)
                if (getattr(a, "rotation_control", None) and mode == "person" and
                    (q == 0 or getattr(a, "coarse_control", None))):
                    from align_visible_sleeve_scan import rotated_scores

                    for j, scores in rotated_scores(points, meshes, sites, body_mesh,
                                                    bool(getattr(a, "avatar_control", None))).items():
                        prefix = f"q{q}/" if q else ""
                        rows.setdefault(f"{k}_vs_{j}", {}).update({prefix + m: v for m, v in scores.items()})
                if mode == "cloth" and q == 0:
                    errors = distances(points, geom)
                    qa[k] = {
                        "points": len(points),
                        "target_median_mm": float(np.median(errors)),
                        "target_p95_mm": float(np.quantile(errors, 0.95)),
                    }
                body = distances(points, body_mesh) if mode == "person" else None
                costs = {c: distances(points, g) for c, g in meshes.items()}
                if body is not None:
                    costs = {c: np.minimum(v, body) for c, v in costs.items()}
                for j in range(2):
                    rep, keep = "repair" + str(j), "keep" + str(j)
                    if rep not in sites or keep not in sites:
                        continue
                    query = f"{k}_vs_{j}"
                    region = (
                        cKDTree(np.vstack([sites[rep], sites[keep]])).query(points)[0]
                        <= 50
                    )
                    diff = costs[rep] - costs[keep]
                    row = rows.setdefault(query, {})
                    for area, values in (("local", diff[region]), ("global", diff)):
                        row[f"{mode}/{q}/{area}"] = {
                            "margin_mm": float(values.mean()) if len(values) else None,
                            "points": len(values),
                        }
    cad = read(a.cad / (sid + ".json"))
    if cad["id"] != gid:
        raise ValueError("CAD results for another garment")
    counts = {}
    methods = [
        f"{mode}/{q}/{area}"
        for mode in ("cloth", "person")
        for q in (0, 5)
        for area in ("global", "local")
    ]
    perturbations = ([f"yaw{sign}/{m}" for sign in (-1, 0, 1) for m in ("raw", "translation", "rigid")]
                     if getattr(a, "rotation_control", None) else [])
    if getattr(a, "avatar_control", None):
        perturbations += [f"yaw{sign}/avatar" for sign in (-1, 0, 1)]
    if getattr(a, "coarse_control", None):
        perturbations += ["q5/" + name for name in perturbations]
    for m in methods + ["image_depth/local_0"] + perturbations:
        passed, correct = [], 0
        for i in range(2):
            for j in range(2):
                actions = []
                for h in ("gather", "plain"):
                    key = f"{h}{i}_vs_{j}"
                    margin = (
                        pixel_control.get(key, {}).get("local_0")
                        if m.startswith("image_depth")
                        else rows.get(key, {}).get(m, {}).get("margin_mm")
                    )
                    x = decision(margin)
                    correct += x == int(h == "gather")
                    actions.append(x)
                passed.append(
                    None not in actions
                    and bool(cad["binary_actions"]["".join(map(str, actions))]["joint"])
                )
        counts[m] = {"correct": correct, "intent": correct == 8, "cad": all(passed)}
    if perturbations:
        old = read(a.rotation_control / (sid + ".json"))
        if old["id"] != gid or old["quality"] != qa or any(v != counts[k] for k, v in old["counts"].items()):
            raise ValueError("Original single-view trial changed")
        for key, recorded in old["scores"].items():
            if any(rows[key][m] != v for m, v in recorded.items()):
                raise ValueError("Unshifted depth score changed")
            actual = rows[key].get("yaw0/raw", {}).get("margin_mm")
            expected = recorded["person/0/local"]["margin_mm"]
            if ((actual is None) != (expected is None) or
                (actual is not None and not np.isclose(actual, expected, atol=1e-8, rtol=0))):
                raise ValueError("Unshifted local distance failed replay")
            if getattr(a, "coarse_control", None):
                x, y = rows[key]["q5/yaw0/raw"], recorded["person/5/local"]
                u, v = x["margin_mm"], y["margin_mm"]
                if (x["points"] != y["points"] or (u is None) != (v is None) or
                    (u is not None and not np.isclose(u, v, atol=1e-8, rtol=0))):
                    raise ValueError("Rounded zero-offset observation failed replay")
        if getattr(a, "avatar_control", None):
            path = getattr(a, "coarse_control", None) or a.avatar_control
            prior = read(path / (sid + ".json"))
            if (prior["id"] != gid or any(counts[k] != v for k, v in prior["counts"].items())
                or any(rows[k][m] != v for k, vals in prior["scores"].items() for m, v in vals.items())):
                raise ValueError("Rigid and translation controls failed to replay")
    return {"id": gid, "scores": rows, "quality": qa, "counts": counts}


def run(a):
    if os.environ.get("PYOPENGL_PLATFORM") != "osmesa":
        raise ValueError("Use the archived OSMesa rendering setup")
    import pyrender
    from OpenGL import GL

    ids = read(a.images / "summary.json")
    proto = read(a.images / "protocol.json")
    control = read(a.pixel_control)
    if control["images"] != digest(a.images / "summary.json") or set(
        control["cases"]
    ) != set(ids):
        raise ValueError("Depth scores belong to a different view")
    if [proto[k] for k in ("body", "config", "reference", "candidate")] != [
        digest(a.body),
        digest(a.config),
        digest(a.references / "summary.json"),
        digest(a.candidates / "summary.json"),
    ]:
        raise ValueError("Different drapes or camera")
    if read(a.cad / "protocol.json")["local"] != digest(a.local / "protocol.json"):
        raise ValueError("CAD trials belong to another local control")
    img = read(a.local / "protocol.json")["images"]
    if img != digest(a.front / "summary.json") or {
        k: {arm: r["mesh"] for arm, r in v["renders"].items()} for k, v in ids.items()
    } != {
        k: {arm: r["mesh"] for arm, r in v["renders"].items()}
        for k, v in read(a.front / "summary.json").items()
    }:
        raise ValueError("Different CAD target mesh roster")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(Path(__file__)),
            "control": digest(a.pixel_control),
            "cad": digest(a.cad / "summary.json"),
            "images": digest(a.images / "summary.json"),
            "primary": "cloth/0/local",
            "points": 2000,
            **({"avatar_control": digest(a.coarse_control / "protocol.json"), "quantized_depth_mm": 5}
               if getattr(a, "coarse_control", None) else {}),
            **({"rigid_control": digest(a.avatar_control / "protocol.json"),
                "avatar": "post-ICP fit to known exposed body beyond 100 mm; 20 mm garment and 8 mm body gates"}
               if getattr(a, "avatar_control", None) else {}),
            **({"old": digest(a.rotation_control / "summary.json"),
                "align": digest(Path(__file__).with_name("align_visible_sleeve_scan.py")),
                "poses": "two signed 5 degree y rotations about observation centroid with signed 10 mm x,z shifts",
                "pose_primary": "all person points, fit beyond 100 mm and grade within 50 mm; no target mesh in fit"}
               if getattr(a, "rotation_control", None) else {}),
        },
    )
    scene, matrix, proj = calibrated_scene(a.body, a.config, proto["yaw_degrees"])
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    body = trimesh.load(a.body, process=False)
    body.vertices[:, 1] -= min(0, float(body.vertices[:, 1].min()))
    cloth = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=(0.72, 0.72, 0.72, 1.0),
        metallicFactor=0.0,
        roughnessFactor=0.9,
        doubleSided=True,
    )
    renderer = pyrender.OffscreenRenderer(*proto["resolution"])
    try:
        if GL.glGetString(GL.GL_RENDERER).decode() != proto["backend"]:
            raise ValueError("Different renderer")
        _, bd = renderer.render(scene)
        camera = (
            scene,
            renderer,
            cloth,
            bd,
            (
                np.ascontiguousarray(body.vertices * 1000),
                np.ascontiguousarray(body.faces),
            ),
            matrix,
            proj,
        )
        totals = {}
        for gid, item in list(ids.items())[:getattr(a, "limit", None)]:
            f = a.out / (gid.split("__")[-1] + ".json")
            if not f.exists():
                record_json(f, score_case(a, camera, gid, item, control["cases"][gid]))
            rec = read(f)
            if rec["id"] != gid:
                raise ValueError("Different saved trial")
            for m, counts in rec["counts"].items():
                totals.setdefault(m, Counter()).update(counts)
        if getattr(a, "limit", None) is None or a.limit >= len(ids):
            record_json(a.out / "summary.json",
                        {"garments": len(ids), "methods": {k: dict(v) for k, v in totals.items()}})
    finally:
        renderer.delete()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rotation-control", type=Path)
    p.add_argument("--avatar-control", type=Path)
    p.add_argument("--coarse-control", type=Path)
    p.add_argument("--limit", type=int)
    for key in (
        "images",
        "front",
        "body",
        "config",
        "references",
        "candidates",
        "pixel-control",
        "cad",
        "local",
        "out",
    ):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    if args.avatar_control and not args.rotation_control:
        p.error("--avatar-control requires the unshifted --rotation-control")
    if args.coarse_control and not args.avatar_control:
        p.error("--coarse-control requires the full-precision exposed-body fit")
    run(args)
