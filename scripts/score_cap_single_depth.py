"""Test the visible depth surface in the calibrated target camera."""

import argparse
import os
from pathlib import Path

import numpy as np
import trimesh
from compare_drape_surfaces import read_surface
from localize_sleeve_damage import digest
from PIL import Image
from prepare_recovered_drapes import record_json
from render_cap_action_queries import read
from score_cap_local_luminance import calibrated_scene, region
from score_cap_local_surfaces import cap_sites


def depth_errors(target, action, quantum):
    observed = (target > 0) & (action > 0)
    a, b = target[observed] * 1000, action[observed] * 1000
    if quantum:
        a, b = np.rint(a / quantum) * quantum, np.rint(b / quantum) * quantum
    error = np.zeros_like(target)
    error[(target > 0) != (action > 0)] = 50
    error[observed] = np.minimum(np.abs(a - b), 50)
    return error


def run(a):
    if os.environ.get("PYOPENGL_PLATFORM") != "osmesa":
        raise ValueError("Use the calibrated OSMesa renderer")
    import pyrender
    from OpenGL import GL

    groups = read(a.images / "summary.json")
    proto = read(a.images / "protocol.json")
    if [proto[k] for k in ("body", "config", "reference", "candidate")] != [
        digest(a.body),
        digest(a.config),
        digest(a.references / "summary.json"),
        digest(a.candidates / "summary.json"),
    ]:
        raise ValueError("Changed camera or simulation inputs")
    width, height = proto["resolution"]
    if width != height:
        raise ValueError("Projected support assumes square observations")
    scene, matrix, proj = calibrated_scene(a.body, a.config, proto["yaw_degrees"])
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    cloth = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=(0.72, 0.72, 0.72, 1.0),
        metallicFactor=0.0,
        roughnessFactor=0.9,
        doubleSided=True,
    )
    renderer = pyrender.OffscreenRenderer(width, height)
    try:
        if GL.glGetString(GL.GL_RENDERER).decode() != proto["backend"]:
            raise ValueError("Different native rendering backend")
        _, body_depth = renderer.render(scene)
        rows = {}
        for gid, case in groups.items():
            sid = gid.split("__")[-1]
            depths, sites = {}, {}
            for k, m in case["renders"].items():
                arm = k[:-1]
                candidate = arm in ("keep", "repair")
                parent = (a.candidates if candidate else a.references) / sid / arm
                rec = read(parent / k[-1] / "result.json")
                mesh = Path(rec["drape"]["final_mesh"])
                if digest(mesh) != m["mesh"]:
                    raise ValueError("Different native mesh")
                v, f = read_surface(mesh, 10)
                node = scene.add(
                    pyrender.Mesh.from_trimesh(
                        trimesh.Trimesh(vertices=v / 1000, faces=f, process=False),
                        material=cloth,
                    )
                )
                _, depth = renderer.render(scene)
                scene.remove_node(node)
                visible = (depth > 0) & (
                    (body_depth == 0) | (depth < body_depth - 1e-5)
                )
                mask = a.images / sid / (k + "_visible.png")
                if digest(mask) != m["mask"]:
                    raise ValueError("Reference mask hash changed")
                with Image.open(mask) as im:
                    if not np.array_equal(visible, np.array(im, dtype=bool)):
                        raise ValueError(
                            "Depth projection does not replay registered camera"
                        )
                depths[k] = depth
                if candidate:
                    spec = parent / (sid + "_specification.json")
                    if digest(spec) != rec["protocol"]["spec_sha256"]:
                        raise ValueError("Changed candidate sewing lines")
                    sites[k], _ = cap_sites(mesh, sid, spec)
            rows[gid] = out = {}
            for j in range(2):
                keep, repair = "keep" + str(j), "repair" + str(j)
                if keep not in sites or repair not in sites:
                    continue
                mask = region(
                    np.concatenate((sites[keep], sites[repair])),
                    width,
                    matrix,
                    proj,
                    50,
                )
                for k in ("plain0", "plain1", "gather0", "gather1"):
                    if k not in depths:
                        continue
                    out[f"{k}_vs_{j}"] = metrics = {}
                    for quantum in (0, 5):
                        diff = depth_errors(
                            depths[k], depths[repair], quantum
                        ) - depth_errors(depths[k], depths[keep], quantum)
                        metrics[f"all_{quantum}"] = float(diff.mean())
                        metrics[f"local_{quantum}"] = float(diff[mask].mean())
        counts = {}
        for method in ("all_0", "local_0", "all_5", "local_5"):
            passed = [
                sum(
                    v[method] * (1 if k.startswith("gather") else -1) > 0
                    for k, v in row.items()
                )
                for row in rows.values()
            ]
            counts[method] = {
                "contrasts": sum(passed),
                "garments": sum(n == 8 for n in passed),
            }
        record_json(
            a.out,
            {
                "source": digest(Path(__file__)),
                "images": digest(a.images / "summary.json"),
                "projection": digest(
                    Path(__file__).with_name("score_cap_local_luminance.py")
                ),
                "counts": counts,
                "cases": rows,
            },
        )
    finally:
        renderer.delete()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("images", "references", "candidates", "config", "body", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
