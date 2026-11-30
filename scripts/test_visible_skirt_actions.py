"""Rank two executable waist edits using a single foreground silhouette or depth image."""

import argparse
import os
from pathlib import Path

import numpy as np
import trimesh
import yaml
from compare_drape_surfaces import read_surface
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save
from score_cap_local_luminance import calibrated_scene


def render(camera, result, expected):
    import pyrender

    path = Path(result["drape"]["final_mesh"])
    if digest(path) != expected:
        raise ValueError("Mesh changed since complete-boundary scoring")
    scene, renderer, body_depth, material = camera
    v, f = read_surface(path, 10)
    node = scene.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(vertices=v/1000, faces=f, process=False),
                                               material=material))
    try:
        depth = renderer.render(scene, flags=pyrender.RenderFlags.DEPTH_ONLY)
    finally:
        scene.remove_node(node)
    mask = (depth > 0) & ((body_depth == 0) | (depth < body_depth-1e-5))
    if not mask.any():
        raise ValueError("No visible cloth")
    return mask, np.rint(depth * 1000 / 5) * 5


def envelope(mask):
    # One height per image column. A missing column has zero occupied extent.
    return np.where(mask.any(axis=0), mask.shape[0]-np.argmax(mask[::-1],axis=0), 0)


def costs(target, candidate):
    m, depth = target
    other, ref = candidate
    def silhouette(a,b):
        return float(np.count_nonzero(a^b)/np.count_nonzero(a|b))
    observed, expected = envelope(m), envelope(other)
    cols = (observed>0) | (expected>0)
    intersection = (depth>0) & (ref>0)
    # Count unmatched foreground pixels in the capped depth loss on their union.
    union = (depth>0) | (ref>0)
    matches = np.minimum(50., np.abs(depth[intersection]-ref[intersection])).sum()
    return {"garment_mask": silhouette(m,other), "person_mask": silhouette(depth>0,ref>0),
            "lower_contour": float(np.abs(observed[cols]-expected[cols]).mean()),
            "person_depth": float((matches+50*(union.sum()-intersection.sum()))/union.sum())}


def run(a):
    if os.environ.get("PYOPENGL_PLATFORM") != "osmesa":
        raise ValueError("Use the registered software renderer")
    import pyrender
    old = read(a.camera_protocol)
    if old["body"] != digest(a.body) or old["config"] != digest(a.config):
        raise ValueError("Unexpected camera config or avatar")
    ids = read(a.study/"protocol.json")["ids"]
    save(a.out/"protocol.json", {"ids": ids, "source":digest(Path(__file__)), "study":digest(a.study/"protocol.json"),
         "camera":digest(a.camera_protocol), "yaw":a.yaw, "observations":"single registered view, garment mask or unsegmented person",
         "primary":"mean absolute difference of the column-wise lower garment silhouette; both CAD tasks and correct action",
         "controls":"garment IoU, whole-person IoU, whole-person 5mm depth with capped 50mm loss"})
    scene, _, _ = calibrated_scene(a.body, a.config, a.yaw)
    # Importing the native camera sets the platform to EGL.
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    size = yaml.safe_load(a.config.read_text())["render"]["config"]["resolution"]
    renderer = pyrender.OffscreenRenderer(*size)
    material = pyrender.MetallicRoughnessMaterial(doubleSided=True)
    try:
        body = renderer.render(scene,flags=pyrender.RenderFlags.DEPTH_ONLY)
        camera = (scene, renderer, body, material)
        all_rows = []
        for gid in ids:
            sid = gid.split("__")[-1]
            full = read(a.study/sid/"scores.json")
            refs = {k:render(camera,read(a.study/sid/k/"result.json"),r["sha256"]) for k,r in full["candidates"].items()}
            cad = read(a.targets[0]/sid/"trace.json")
            grades = {(r["truth"],str(r["repeat"])): r["supplied_joint"] for r in cad["observations"]}
            rows = []
            for row in full["rows"]:
                truth, repeat = row["truth"],row["repeat"]
                rel = Path(sid)/truth/repeat/"result.json"
                path = next(base/rel for base in a.targets if (base/rel).exists())
                target = render(camera,read(path),row["observed"]["sha256"])
                errors = {k:costs(target,v) for k,v in refs.items()}
                margins = {k:float(errors["undo"][k]-v) for k,v in errors["keep"].items()}
                predictions = {k:("keep" if v>0 else "undo" if v<0 else None) for k,v in margins.items()}
                rows.append({"truth":truth, "repeat":repeat,"signed_margin":margins, "choices":predictions,
                             "joint":{k:pred==truth and grades[(truth,repeat)] for k,pred in predictions.items()}})
            save(a.out/(sid+".json"),{"id":gid,"rows":rows})
            all_rows.extend(rows)
        save(a.out/"summary.json",{k:sum(r["joint"][k] for r in all_rows) for k in all_rows[0]["joint"]})
    finally:
        renderer.delete()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("body","config","camera-protocol","study","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--targets",type=Path,nargs="+",required=True)
    parser.add_argument("--yaw",type=float,default=0)
    run(parser.parse_args())
