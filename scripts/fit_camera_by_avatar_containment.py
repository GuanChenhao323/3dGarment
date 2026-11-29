"""Estimate a shared camera by projecting the known avatar inside the RGB silhouette."""

import argparse
import os
from pathlib import Path

import numpy as np
import trimesh
import yaml
from PIL import Image

from estimate_cap_query_camera import grade, view
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read


def foreground(rgb):
    return np.min(rgb, axis=2) < 245


def body_projections(body, config, angles):
    if os.environ.get("PYOPENGL_PLATFORM") != "osmesa":
        raise ValueError("Select the OSMesa software backend")
    import pyrender
    from OpenGL import GL
    from pygarment.meshgen.render import pythonrender as native

    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    mesh = trimesh.load(body, process=False)
    mesh.vertices[:, 1] -= min(0, float(mesh.vertices[:, 1].min()))
    person = pyrender.Mesh.from_trimesh(
        mesh,
        material=pyrender.MetallicRoughnessMaterial(
            baseColorFactor=(0, 0, 0, 1), metallicFactor=0.658, roughnessFactor=0.5
        ),
    )
    scene = pyrender.Scene(bg_color=(1.0, 1.0, 1.0, 0.0))
    scene.add(person)
    camera = yaml.safe_load(config.read_text())["render"]["config"]
    native.create_camera(
        pyrender,
        person,
        scene,
        "front",
        camera_location=camera["front_camera_location"],
    )
    native.create_lights(scene, intensity=80.0)
    node = scene.main_camera_node
    front = scene.get_pose(node).copy()
    pivot = mesh.bounds.mean(axis=0)
    renderer = pyrender.OffscreenRenderer(*camera["resolution"])
    try:
        backend = GL.glGetString(GL.GL_RENDERER).decode()
        if not any(name in backend.lower() for name in ("softpipe", "llvmpipe")):
            raise ValueError("Expected software rasterization")
        masks = {}
        for angle in angles:
            rotation = trimesh.transformations.rotation_matrix(
                np.deg2rad(angle), [0, 1, 0], pivot
            )
            scene.set_pose(node, rotation @ front)
            rgb, depth = renderer.render(scene)
            masks[angle] = (depth > 0) & foreground(rgb)
        return masks, backend
    finally:
        renderer.delete()


def fit(a):
    base = read(a.views / "0/protocol.json")
    if (base["body"], base["config"]) != (digest(a.body), digest(a.config)):
        raise ValueError("Avatar or camera calibration differs from the experiment")
    angles = sorted(a.grid)
    if (
        len(angles) < 2
        or len(set(angles)) != len(angles)
        or set(angles) & set(a.query)
        or min(a.query) <= angles[0]
        or max(a.query) >= angles[-1]
    ):
        raise ValueError("Query yaw must be between registered template views")
    masks, backend = body_projections(a.body, a.config, angles)
    if backend != base["backend"]:
        raise ValueError("Camera and candidate renderers differ")
    areas = {d: int(m.sum()) for d, m in masks.items()}
    if min(areas.values()) == 0:
        raise ValueError("Empty projected avatar")
    out = {}
    for yaw in a.query:
        folder, rows = view(a, yaw)
        for gid, item in rows.items():
            for key in ("plain0", "plain1", "gather0", "gather1"):
                m = item["renders"][key]
                path = folder / gid.split("__")[-1] / (key + ".png")
                if digest(path) != m["image"]:
                    raise ValueError("Query RGB changed")
                with Image.open(path) as img:
                    observed = foreground(np.asarray(img.convert("RGB")))
                # Clothing may conceal the body or extend its outline. Only a body
                # pixel projected outside the complete subject contradicts this pose.
                costs = {
                    d: int((proj & ~observed).sum()) / areas[d]
                    for d, proj in masks.items()
                }
                angle = min(angles, key=lambda d: (costs[d], abs(d), d))
                out.setdefault(gid, {})[f"{yaw}/{key}"] = {
                    "angle": angle,
                    "rgb": m["image"],
                    "outside_fraction": costs[angle],
                    "costs": {str(d): v for d, v in costs.items()},
                }
    record_json(
        a.estimates,
        {
            "source": digest(Path(__file__)),
            "templates": angles,
            "protocol": digest(a.views / "0/protocol.json"),
            "backend": backend,
            "areas": {str(d): n for d, n in areas.items()},
            "queries": a.query,
            "cases": out,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="task", required=True)
    for name in ("fit", "grade"):
        cmd = sp.add_parser(name)
        cmd.add_argument("--views", type=Path, required=True)
        cmd.add_argument("--estimates", type=Path, required=True)
        if name == "fit":
            cmd.add_argument("--query", type=int, nargs="+", required=True)
            cmd.add_argument("--body", type=Path, required=True)
            cmd.add_argument("--config", type=Path, required=True)
            cmd.add_argument(
                "--grid", type=int, nargs="+", default=list(range(-15, 16, 2))
            )
        else:
            cmd.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.task == "fit":
        fit(args)
    else:
        grade(args, Path(__file__))
