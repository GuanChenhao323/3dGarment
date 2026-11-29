"""Select a repair from an ordinary target image near projected candidate sewing lines."""

import argparse
from pathlib import Path

import numpy as np
import trimesh
import yaml
from localize_sleeve_damage import digest
from PIL import Image, ImageDraw
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read
from score_cap_local_surfaces import cap_sites
from score_rendered_appearance import features


def calibrated_scene(body, config, yaw):
    import pyrender
    from pygarment.meshgen.render import pythonrender as native

    body = trimesh.load(body, process=False)
    body.vertices[:, 1] -= min(0, float(body.vertices[:, 1].min()))
    cam = yaml.safe_load(config.read_text())["render"]["config"]
    scene = pyrender.Scene(bg_color=(1.0, 1.0, 1.0, 0.0))
    person = pyrender.Mesh.from_trimesh(
        body,
        material=pyrender.MetallicRoughnessMaterial(
            baseColorFactor=(0.0, 0.0, 0.0, 1.0),
            metallicFactor=0.658,
            roughnessFactor=0.5,
        ),
    )
    scene.add(person)
    native.create_camera(
        pyrender,
        person,
        scene,
        "front",
        camera_location=cam["front_camera_location"],
    )
    node = scene.main_camera_node
    rotation = trimesh.transformations.rotation_matrix(
        np.deg2rad(yaw), [0, 1, 0], body.bounds.mean(axis=0)
    )
    proj = node.camera.get_projection_matrix(*cam["resolution"])
    scene.set_pose(node, rotation @ scene.get_pose(node))
    native.create_lights(scene, intensity=80.0)
    return scene, proj @ np.linalg.inv(scene.get_pose(node)), proj


def region(points, size, matrix, proj, radius):
    pixels = Image.new("1", (size, size))
    pen = ImageDraw.Draw(pixels)
    clip = np.c_[points / 1000, np.ones(len(points))] @ matrix.T
    if np.any(clip[:, 3] <= 0):
        raise ValueError("Candidate sleeve lies behind camera")
    xy = clip[:, :2] / clip[:, 3:4]
    for (x, y), depth in zip(xy, clip[:, 3], strict=True):
        u, v = (1 + x) * size / 2 - 0.5, (1 - y) * size / 2 - 0.5
        rx, ry = 0.0005 * size * radius * np.diag(proj)[:2] / depth
        pen.ellipse((u - rx, v - ry, u + rx, v + ry), fill=1)
    mask = np.asarray(pixels, dtype=bool)
    if not mask.any():
        raise ValueError("Empty projected candidate region")
    return mask


def run(a):
    manifest = read(a.images / "protocol.json")
    if (
        manifest["candidate"] != digest(a.candidates / "summary.json")
        or manifest["body"] != digest(a.body)
        or manifest["config"] != digest(a.config)
    ):
        raise ValueError("Different candidate or camera")
    _, matrix, proj = calibrated_scene(a.body, a.config, manifest["yaw_degrees"])
    rows = {}
    groups = read(a.images / "summary.json")
    for gid, case in groups.items():
        sid = gid.split("__")[-1]
        gray, sites = {}, {}
        for k, meta in case["renders"].items():
            file = a.images / sid / (k + ".png")
            if digest(file) != meta["image"]:
                raise ValueError("Image changed")
            with Image.open(file) as im:
                gray[k] = features(im)[0]
            arm = k[:-1]
            if arm in ("keep", "repair"):
                parent = a.candidates / sid / arm
                rec = read(parent / k[-1] / "result.json")
                mesh = Path(rec["drape"]["final_mesh"])
                spec = parent / (sid + "_specification.json")
                if (
                    digest(spec) != rec["protocol"]["spec_sha256"]
                    or digest(mesh) != meta["mesh"]
                ):
                    raise ValueError("Image differs from candidate mesh")
                sites[k], _ = cap_sites(mesh, sid, spec)
        rows[gid] = out = {}
        for j in range(2):
            a0, a1 = "keep" + str(j), "repair" + str(j)
            if a0 not in sites or a1 not in sites:
                continue
            size = gray[a0].shape[0]
            pts = np.concatenate((sites[a0], sites[a1]))
            masks = {str(r): region(pts, size, matrix, proj, r) for r in (25, 50, 100)}
            for target in ("gather0", "gather1", "plain0", "plain1"):
                if target not in gray:
                    continue
                # Positive indicates that the keep action fits the RGB observation better.
                advantage = np.abs(gray[target] - gray[a1]) - np.abs(
                    gray[target] - gray[a0]
                )
                key = f"{target}_vs_{j}"
                sign = 1 if target.startswith("gather") else -1
                archived = case["margins"][key]["luminance"]
                if abs(float(advantage.mean()) * sign - archived) > 1e-7:
                    raise ValueError("Whole-image comparison did not replay")
                out[key] = {r: float(advantage[m].mean()) for r, m in masks.items()}
                out[key]["global"] = sign * archived
    counts = {}
    for r in ("global", "25", "50", "100"):
        passed = [
            sum(
                v[r] * (1 if k.startswith("gather") else -1) > 0
                for k, v in case.items()
            )
            for case in rows.values()
        ]
        counts[r] = {"contrasts": sum(passed), "garments": sum(n == 8 for n in passed)}
    record_json(
        a.out,
        {
            "source": digest(Path(__file__)),
            "images": digest(a.images / "summary.json"),
            "primary_radius_mm": 50,
            "counts": counts,
            "cases": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("body", "config", "images", "candidates", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
