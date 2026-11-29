"""Render the same simulated targets and executable candidates with an occluding avatar."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import trimesh
import yaml
from PIL import Image

from compare_drape_surfaces import read_surface
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from score_cap_view_alignment import loss
from score_rendered_appearance import features, scores


def read(path):
    return json.loads(path.read_text())


def run(a):
    if os.environ.get("PYOPENGL_PLATFORM") != "osmesa":
        raise ValueError("Use the OSMesa CPU renderer")
    import pyrender
    from OpenGL import GL
    from pygarment.meshgen.render import pythonrender as native

    # The upstream camera module changes this variable during import.
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"

    reg = read(a.references / "registration.json")
    study = read(a.candidates / "summary.json")
    prior = read(a.candidates / "protocol.json")
    if (
        set(reg["cases"]) != set(study)
        or reg["config"] != digest(a.config)
        or prior["reference_registration"] != digest(a.references / "registration.json")
    ):
        raise ValueError("Reference and candidate registrations disagree")
    a.out.mkdir(parents=True, exist_ok=True)
    camera = yaml.safe_load(a.config.read_text())["render"]["config"]
    width, height = camera["resolution"]
    body_mesh = trimesh.load(a.body, process=False)
    body_mesh.vertices[:, 1] -= min(0, float(body_mesh.vertices[:, 1].min()))
    person = pyrender.Mesh.from_trimesh(
        body_mesh,
        material=pyrender.MetallicRoughnessMaterial(
            baseColorFactor=(0.0, 0.0, 0.0, 1.0),
            metallicFactor=0.658,
            roughnessFactor=0.5,
        ),
    )
    cloth = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=(0.72, 0.72, 0.72, 1.0),
        metallicFactor=0.0,
        roughnessFactor=0.9,
        doubleSided=True,
    )
    scene = pyrender.Scene(bg_color=(1.0, 1.0, 1.0, 0.0))
    scene.add(person)
    native.create_camera(
        pyrender,
        person,
        scene,
        "front",
        camera_location=camera["front_camera_location"],
    )
    native.create_lights(scene, intensity=80.0)
    if a.yaw_degrees:
        pivot = body_mesh.bounds.mean(axis=0)
        rotation = trimesh.transformations.rotation_matrix(
            np.deg2rad(a.yaw_degrees), [0, 1, 0], pivot
        )
        camera_node = scene.main_camera_node
        scene.set_pose(camera_node, rotation @ scene.get_pose(camera_node))
    renderer = pyrender.OffscreenRenderer(width, height)
    try:
        backend = GL.glGetString(GL.GL_RENDERER).decode()
        if not any(name in backend.lower() for name in ("llvmpipe", "softpipe")):
            raise ValueError("Expected software rasterization")
        _, background = renderer.render(scene)
        record_json(
            a.out / "protocol.json",
            {
                "source": digest(Path(__file__)),
                "body": digest(a.body),
                "config": digest(a.config),
                "reference": digest(a.references / "summary.json"),
                "candidate": digest(a.candidates / "summary.json"),
                "backend": backend,
                "resolution": [width, height],
                "yaw_degrees": a.yaw_degrees,
                "cloth_color": [0.72] * 3,
            },
        )
        summary = {}
        for gid in reg["cases"]:
            sid = gid.split("__")[-1]
            dest = a.out / sid
            dest.mkdir(exist_ok=True)
            images, masks, hashes = {}, {}, {}
            for arm in ("plain", "gather", "keep", "repair"):
                origin = a.references if arm in ("plain", "gather") else a.candidates
                for i in range(2):
                    key = arm + str(i)
                    trial = origin / sid / arm / str(i) / "result.json"
                    rec = read(trial)
                    if rec["protocol"]["id"] != gid or rec["protocol"]["repeat"] != i:
                        raise ValueError("Mismatched simulation input")
                    if rec.get("failure"):
                        continue
                    mesh = Path(rec["drape"]["final_mesh"])
                    vertices, faces = read_surface(mesh, 10)
                    shape = trimesh.Trimesh(
                        vertices=vertices / 1000, faces=faces, process=False
                    )
                    node = scene.add(pyrender.Mesh.from_trimesh(shape, material=cloth))
                    rgb, depth = renderer.render(scene)
                    scene.remove_node(node)
                    rgb = np.where(depth[:, :, None] > 0, rgb, np.uint8(255))
                    visible = (depth > 0) & (
                        (background == 0) | (depth < background - 1e-5)
                    )
                    if not visible.any() or visible.mean() > 0.8:
                        raise ValueError("Unexpected visible cloth area")
                    masks[key] = visible
                    img = Image.fromarray(rgb)
                    file = dest / (key + ".png")
                    if file.exists():
                        with Image.open(file) as saved:
                            if not np.array_equal(saved, rgb):
                                raise ValueError("Existing research image differs")
                    else:
                        img.save(file)
                    images[key] = features(img)
                    mask_file = dest / (key + "_visible.png")
                    if mask_file.exists():
                        with Image.open(mask_file) as saved:
                            if not np.array_equal(saved, visible):
                                raise ValueError("Existing cloth mask differs")
                    else:
                        Image.fromarray(visible).save(mask_file)
                    hashes[key] = {
                        "image": digest(file),
                        "mask": digest(mask_file),
                        "mesh": digest(mesh),
                        "visible_pixels": int(visible.sum()),
                    }
            margins = {}
            for kind, good, bad in (
                ("plain", "repair", "keep"),
                ("gather", "keep", "repair"),
            ):
                for i in range(2):
                    for j in range(2):
                        q, c, w = kind + str(i), good + str(j), bad + str(j)
                        if not all(k in images for k in (q, c, w)):
                            continue
                        delta = np.subtract(
                            scores(images[q], images[c]), scores(images[q], images[w])
                        )
                        margins[q + "_vs_" + str(j)] = {
                            "visible_cloth": loss(masks[q], masks[w])
                            - loss(masks[q], masks[c]),
                            "luminance": float(delta[0]),
                            "gradient": float(delta[1]),
                        }
            summary[gid] = {"renders": hashes, "margins": margins}
            record_json(dest / "scores.json", summary[gid])
        record_json(a.out / "summary.json", summary)
    finally:
        renderer.delete()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("references", "candidates", "config", "body", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--yaw-degrees", type=float, default=0)
    run(p.parse_args())
