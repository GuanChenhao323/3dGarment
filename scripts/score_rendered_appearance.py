"""Compare native front-view renders to the input photograph using a CPU-only renderer."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import trimesh
import yaml
from PIL import Image
from scipy.ndimage import gaussian_filter, sobel


def features(image):
    # Composite reduced-resolution pictures on opaque white before comparing luminance.
    rgba = image.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, "white")
    bg.alpha_composite(rgba)
    small = bg.convert("L").resize((256, 256), Image.Resampling.LANCZOS)
    gray = gaussian_filter(np.asarray(small, dtype=np.float32) / 255, 1.0)
    gradient = np.stack((sobel(gray, axis=0), sobel(gray, axis=1)))
    return gray, gradient


def scores(a, b):
    l1 = float(np.abs(a[0] - b[0]).mean())
    norm = np.linalg.norm(a[1]) * np.linalg.norm(b[1])
    return -l1, float(np.sum(a[1] * b[1]) / norm) if norm else 0.0


def photograph(dataset, gid):
    batch, body, sid = gid.split("__")
    with Image.open(dataset / batch / body / sid / (sid + "_render_front.png")) as im:
        return features(im)


class MissingTextureCoordinates(ValueError):
    pass


def indexed_texture_mesh(pyrender, path, default):
    if all(p.texcoord_0 is not None for p in default.primitives):
        return default, False
    if len(default.primitives) != 1:
        raise ValueError("Expected one native garment material")
    vertices, uv, faces, texture_faces = [], [], [], []
    with open(path) as stream:
        for line in stream:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "v":
                vertices.append([float(x) for x in parts[1:4]])
            elif parts[0] == "vt":
                uv.append([float(x) for x in parts[1:3]])
            elif parts[0] == "f":
                refs = [corner.split("/") for corner in parts[1:]]
                if len(refs) != 3 or any(len(c) < 2 or not c[1] for c in refs):
                    raise MissingTextureCoordinates(
                        "Native face lacks texture coordinates"
                    )
                faces.append([int(c[0]) - 1 for c in refs])
                texture_faces.append([int(c[1]) - 1 for c in refs])
    vertices, uv = np.asarray(vertices) * 0.01, np.asarray(uv)
    faces, texture_faces = np.asarray(faces), np.asarray(texture_faces)
    if (
        min(faces.min(), texture_faces.min()) < 0
        or faces.max() >= len(vertices)
        or texture_faces.max() >= len(uv)
    ):
        raise MissingTextureCoordinates("Out-of-range native OBJ corner indices")
    normals = trimesh.Trimesh(vertices, faces, process=False).vertex_normals
    primitive = pyrender.Primitive(
        positions=vertices[faces].reshape(-1, 3),
        normals=normals[faces].reshape(-1, 3),
        texcoord_0=uv[texture_faces].reshape(-1, 2),
        material=default.primitives[0].material,
    )
    return pyrender.Mesh([primitive]), True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "dataset", "config", "body", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    if os.environ.get("PYOPENGL_PLATFORM") != "osmesa":
        raise ValueError("Select the OSMesa software backend")
    import pyrender

    renderer = pyrender.OffscreenRenderer(256, 256)
    try:
        from OpenGL import GL
        from pygarment.meshgen.render import pythonrender as native

        # The release module sets an EGL default on import; this context is OSMesa.
        os.environ["PYOPENGL_PLATFORM"] = "osmesa"
        backend = GL.glGetString(GL.GL_RENDERER).decode()
        if "llvmpipe" not in backend.lower() and "softpipe" not in backend.lower():
            raise ValueError(f"Expected software rendering, got {backend}")
        cam = yaml.safe_load(args.config.read_text())["render"]["config"]
        body = trimesh.load(args.body, process=False)
        vertices = np.asarray(body.vertices) * 100
        vertices[:, 1] -= min(0, float(vertices[:, 1].min()))
        metrics = json.loads((args.study / "metrics.json").read_text())["cases"]
        ids = (args.study / "ids.txt").read_text().splitlines()
        if len(set(ids)) != 36 or ids != [r["id"] for r in metrics]:
            raise ValueError("Expected 36 matched design IDs")
        chosen = metrics[:3] if args.pilot else metrics[3:]
        observations = [photograph(args.dataset, r["id"]) for r in chosen]
        rows = []
        for i, c in enumerate(chosen):
            sid = c["id"].split("__")[-1]
            arms, cache = {}, {}
            methods = (
                ("native", "raw", "model", "length")
                if args.pilot
                else ("raw", "model", "length")
            )
            for arm in methods:
                r = json.loads(
                    (args.study / "simulations" / sid / arm / "result.json").read_text()
                )
                if (r["protocol"]["id"], r["protocol"]["arm"]) != (c["id"], arm):
                    raise ValueError("Wrong native simulation")
                if r.get("failure"):
                    arms[arm] = {"failure": r["failure"]}
                    continue
                path = r["drape"]["final_mesh"]
                if path not in cache:
                    cloth, person = native.load_meshes(
                        SimpleNamespace(g_sim=path), vertices, body.faces
                    )
                    try:
                        cloth, restored_uv = indexed_texture_mesh(pyrender, path, cloth)
                    except MissingTextureCoordinates as exc:
                        cache[path] = {"appearance_failure": str(exc)}
                        arms[arm] = {
                            **cache[path],
                            "surface_mm": c["arms"][arm]["surface_mm"],
                            "geometry": r["protocol"]["spec_sha256"],
                        }
                        continue
                    scene = pyrender.Scene(bg_color=(1.0, 1.0, 1.0, 0.0))
                    scene.add(cloth)
                    scene.add(person)
                    native.create_camera(
                        pyrender,
                        person,
                        scene,
                        "front",
                        camera_location=cam["front_camera_location"],
                    )
                    native.create_lights(scene, intensity=80.0)
                    rgb, depth = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
                    rgb = rgb[:, :, :3].copy()
                    rgb[depth <= 0] = 255
                    feat = features(Image.fromarray(rgb))
                    photo_scores = [scores(feat, ref) for ref in observations]
                    cache[path] = {
                        "restored_indexed_uv": restored_uv,
                        "negative_luminance_mae": [t[0] for t in photo_scores],
                        "gradient_cosine": [t[1] for t in photo_scores],
                    }
                arms[arm] = {
                    **cache[path],
                    "surface_mm": c["arms"][arm]["surface_mm"],
                    "geometry": r["protocol"]["spec_sha256"],
                }
            rows.append({"id": c["id"], "arms": arms, "photo_index": i})
        with args.out.open("x") as f:
            json.dump({"backend": backend, "cases": rows}, f, indent=2)
    finally:
        renderer.delete()


if __name__ == "__main__":
    main()
