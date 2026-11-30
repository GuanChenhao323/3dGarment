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


def render(camera, result, expected, raw_depth=False):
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
    return mask, depth * 1000 if raw_depth else np.rint(depth * 1000 / 5) * 5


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


def library_margins(target, libraries, upper_stop):
    """Match an unknown material jointly, or estimate it from the upper body before ranking edits."""
    full, upper = {}, {}
    for name, images in libraries.items():
        full[name] = {arm:costs(target, image) for arm,image in images.items()}
        upper[name] = np.mean([upper_depth_loss(target[1][:upper_stop], image[1][:upper_stop])
                               for image in images.values()])
    values = {}
    for label, subset in (("all",list(libraries)), ("alternatives",[k for k in libraries if k!="original"])):
        best = min(subset, key=upper.get)
        for metric in full[best]["keep"]:
            distance = {arm:min(full[k][arm][metric] for k in subset) for arm in ("keep","undo")}
            values[label+"/minimum/"+metric] = float(distance["undo"]-distance["keep"])
            values[label+"/upper_fit/"+metric] = float(full[best]["undo"][metric]-full[best]["keep"][metric])
    return values, {k:float(v) for k,v in upper.items()}


def upper_depth_loss(a,b):
    # Head and upper torso of the registered person. Include pixels visible in just one image.
    valid = (a>0) & (b>0)
    support = (a>0) | (b>0)
    error = np.minimum(50.,np.abs(a[valid]-b[valid])).sum() + 50*(support.sum()-valid.sum())
    return float(error/support.sum())


def shifted_image(image, dy, dx):
    moved = np.zeros_like(image)
    h, w = image.shape
    moved[max(0,dy):min(h,h+dy), max(0,dx):min(w,w+dx)] = image[max(0,-dy):min(h,h-dy), max(0,-dx):min(w,w-dx)]
    return moved


def registration_checks(target, refs, truth, cad_pass):
    from scipy.ndimage import binary_dilation, binary_erosion

    # Foreground area survives an integer translation when the person is fully in frame.
    # Every admissible one-pixel annotation contains the erosion and lies inside the dilation.
    mask = target[0]
    size = int(mask.sum())
    areas = {arm: int(image[0].sum()) for arm, image in refs.items()}
    other = "undo" if truth == "keep" else "keep"
    def area_pass(n):
        return bool(cad_pass and abs(n - areas[truth]) < abs(n - areas[other]))
    neighborhood = np.ones((3, 3), dtype=bool)
    lo = int(binary_erosion(mask, structure=neighborhood).sum())
    hi = int(binary_dilation(mask, structure=neighborhood).sum())
    results = {"garment_area": area_pass(size), "garment_area_band1": area_pass(lo) and area_pass(hi)}
    for radius in (1, 3):
        trials = []
        for dy in (-radius, 0, radius):
            for dx in (-radius, 0, radius):
                if dy == dx == 0:
                    continue
                shifted = tuple(shifted_image(im, dy, dx) for im in target)
                err = {arm: costs(shifted, ref) for arm, ref in refs.items()}
                trials.append({k: cad_pass and val < err[other][k] for k, val in err[truth].items()})
        results.update({f"shift{radius}/{k}": all(row[k] for row in trials) for k in trials[0]})
    return results


def run(a):
    if os.environ.get("PYOPENGL_PLATFORM") != "osmesa":
        raise ValueError("Use the registered software renderer")
    import pyrender
    old = read(a.camera_protocol)
    if old["body"] != digest(a.body) or old["config"] != digest(a.config):
        raise ValueError("Unexpected camera config or avatar")
    ids = read(a.study/"protocol.json")["ids"]
    protocol = {"ids": ids, "source":digest(Path(__file__)), "study":digest(a.study/"protocol.json"),
         "camera":digest(a.camera_protocol), "yaw":a.yaw, "observations":"single registered view, garment mask or unsegmented person",
         "primary":"mean absolute difference of the column-wise lower garment silhouette; both CAD tasks and correct action",
         "controls":"garment IoU, whole-person IoU, whole-person 5mm depth with capped 50mm loss"}
    if getattr(a, "registration_checks", False):
        protocol["registration_checks"] = "joint pass at all eight horizontal, vertical and diagonal target shifts at each radius; zero padding"
    if a.extra_library:
        if len({path.name for path in a.extra_library}) != len(a.extra_library):
            raise ValueError("Material libraries must have distinct names")
        for path in a.extra_library:
            if read(path/"protocol.json")["ids"] != ids:
                raise ValueError("Material libraries use different rosters")
        protocol["extra_libraries"] = {p.name:digest(p/"protocol.json") for p in a.extra_library}
        protocol["material_rule"] = "minimum discrepancy or mean candidate discrepancy in top 40 percent of avatar height in pixels"
    save(a.out/"protocol.json", protocol)
    scene, _, _ = calibrated_scene(a.body, a.config, a.yaw)
    # Importing the native camera sets the platform to EGL.
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    size = yaml.safe_load(a.config.read_text())["render"]["config"]["resolution"]
    renderer = pyrender.OffscreenRenderer(*size)
    material = pyrender.MetallicRoughnessMaterial(doubleSided=True)
    try:
        body = renderer.render(scene,flags=pyrender.RenderFlags.DEPTH_ONLY)
        body_y = np.where(body>0)[0]
        upper_stop = int(body_y.min()+0.4*(body_y.max()-body_y.min()))
        camera = (scene, renderer, body, material)
        all_rows = []
        for gid in ids:
            sid = gid.split("__")[-1]
            full = read(a.study/sid/"scores.json")
            refs = {k:render(camera,read(a.study/sid/k/"result.json"),r["sha256"]) for k,r in full["candidates"].items()}
            libraries = {"original":refs}
            for path in a.extra_library:
                extra = read(path/sid/"scores.json")
                images = {}
                for arm, desc in extra["candidates"].items():
                    for check in (a.study,path):
                        if digest(check/sid/arm/(sid+"_specification.json")) != read(a.study/sid/arm/"result.json")["stamp"]["cut"]:
                            raise ValueError("Executable cut differs across material libraries")
                    images[arm] = render(camera,read(path/sid/arm/"result.json"),desc["sha256"])
                libraries[path.name] = images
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
                upper = {}
                if a.extra_library:
                    extra, upper = library_margins(target, libraries, upper_stop)
                    margins.update(extra)
                predictions = {k:("keep" if v>0 else "undo" if v<0 else None) for k,v in margins.items()}
                rows.append({"truth":truth, "repeat":repeat,"signed_margin":margins, "choices":predictions,"upper_cost":upper,
                             "joint":{k:pred==truth and grades[(truth,repeat)] for k,pred in predictions.items()}})
                if getattr(a, "registration_checks", False):
                    rows[-1]["joint"].update(registration_checks(target, refs, truth, grades[(truth,repeat)]))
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
    parser.add_argument("--extra-library",type=Path,nargs="+",default=[],help="Additional candidate sets for unknown-material ranking")
    parser.add_argument("--yaw",type=float,default=0)
    parser.add_argument("--registration-checks", action="store_true", help="Score robustness to uncorrected 1 and 3 pixel registration errors")
    run(parser.parse_args())
