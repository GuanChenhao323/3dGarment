"""Choose one waist-to-hip depth measurement using only the two executable references."""

import argparse
import os
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import binary_erosion, maximum_filter, median_filter, minimum_filter

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save
from score_cap_local_luminance import calibrated_scene
from test_visible_skirt_actions import render


def waist_mask(shared, body):
    mask = binary_erosion(shared, structure=np.ones((7, 7)))
    ys = np.nonzero(body)[0]
    start, stop = np.rint(ys.min() + np.array([.36, .52]) * np.ptp(ys)).astype(int)
    mask[:start] = False
    mask[stop + 1:] = False
    return mask


def pick(refs, body):
    mask = waist_mask(refs["keep"][0] & refs["undo"][0], body)
    if not mask.any():
        return {}
    fields = [median_filter(refs[k][1], size=5) for k in ("keep", "undo")]
    lo = [minimum_filter(f, size=3) for f in fields]
    hi = [maximum_filter(f, size=3) for f in fields]
    # A signed gap remains positive only if both sets of possible readings are disjoint.
    forward, reverse = lo[1] - hi[0], lo[0] - hi[1]
    robust = np.maximum(forward, reverse)
    sites = {}
    for method, quality in (("interval", robust), ("nominal", np.abs(fields[0]-fields[1]))):
        y, x = np.unravel_index(np.argmax(np.where(mask, quality, -np.inf)), mask.shape)
        ordinary_order = bool(forward[y,x] >= reverse[y,x]) if method == "interval" else fields[0][y,x] <= fields[1][y,x]
        if method == "interval":
            threshold = (hi[0][y,x]+lo[1][y,x])/2 if ordinary_order else (hi[1][y,x]+lo[0][y,x])/2
        else:
            threshold = (fields[0][y,x]+fields[1][y,x])/2
        sites[method] = {"yx": [int(y),int(x)], "keep_nearer": bool(ordinary_order),
                         "mid_mm": float(threshold), "ref_gap_mm": float(robust[y,x])}
    return sites


def grade(field, site, truth, cad):
    if site is None:
        return {"nominal": False, "shift1": False, "shift1_noise2": False, "shift1_noise5": False}
    y,x = site["yx"]
    margin = field[y-1:y+2,x-1:x+2] - site["mid_mm"]
    if site["keep_nearer"] == (truth == "keep"):
        margin = -margin
    valid = field[y-1:y+2,x-1:x+2] > 0
    worst = float(margin.min()) if valid.all() else float("-inf")
    return {"nominal": bool(cad and valid[1,1] and margin[1,1]>0),
            **{k: bool(cad and worst > e) for k,e in (("shift1",0),("shift1_noise2",2),("shift1_noise5",5))}}


def run(a):
    import pyrender
    reg = read(a.camera_protocol)
    if reg["body"] != digest(a.body) or reg["config"] != digest(a.config):
        raise ValueError("Unregistered camera inputs")
    ids = read(a.study/"protocol.json")["ids"]
    if read(a.study/"protocol.json")["study"] != digest(a.targets/"protocol.json"):
        raise ValueError("References come from different targets")
    save(a.out/"protocol.json", {"ids": ids, "source": digest(Path(__file__)), "camera": digest(a.camera_protocol),
         "renderer": digest(Path(__file__).with_name("test_visible_skirt_actions.py")),
         "study": digest(a.study/"protocol.json"), "targets": digest(a.targets/"protocol.json"),
         "yaw": a.yaw, "measurement": "unquantized registered person depth; median of 5x5 pixels; target shift up to one pixel on each axis",
         "selection": "36-52 percent of avatar image height; maximize worst-reference interval gap; compare maximum nominal separation"})
    scene, _, _ = calibrated_scene(a.body, a.config, a.yaw)
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    renderer = pyrender.OffscreenRenderer(*yaml.safe_load(a.config.read_text())["render"]["config"]["resolution"])
    try:
        body = renderer.render(scene,flags=pyrender.RenderFlags.DEPTH_ONLY)
        camera = (scene,renderer,body,pyrender.MetallicRoughnessMaterial(doubleSided=True))
        all_rows = []
        for gid in ids:
            sid = gid.split("__")[-1]
            ref = a.study/sid
            scores = read(ref/"scores.json")
            refs = {k: render(camera, read(ref/k/"result.json"), v["sha256"], True) for k,v in scores["candidates"].items()}
            sites = pick(refs, body)
            rows = []
            observed = {"keep": [], "undo": []}
            trace = read(a.targets/sid/"trace.json")["observations"]
            for obs, t in zip(scores["rows"], trace, strict=True):
                truth, rep = obs["truth"], obs["repeat"]
                if truth != t["truth"] or int(rep) != t["repeat"]:
                    raise ValueError("Different target observation")
                p = a.targets/sid/truth/str(rep)/"result.json"
                cloth, depth = render(camera, read(p), obs["observed"]["sha256"], True)
                field = median_filter(depth,size=5)
                observed[truth].append((cloth, depth, field))
                rows.append({method: grade(field,sites.get(method),truth,t["supplied_joint"]) for method in ("interval","nominal")})
            bounds = []
            for keep in observed["keep"]:
                for undo in observed["undo"]:
                    domain = waist_mask(keep[0] & undo[0] & refs["keep"][0] & refs["undo"][0], body)
                    if not domain.any():
                        bounds.append(None)
                        continue
                    # On this shared cloth interior a midpoint reading can agree with either history
                    # once its allowed absolute error reaches half the maximum separation.
                    bounds.append({"pixels": int(domain.sum()), "raw_half_max_mm": float(np.max(np.abs(keep[1][domain]-undo[1][domain]))/2),
                                   "median_half_max_mm": float(np.max(np.abs(keep[2][domain]-undo[2][domain]))/2)})
            save(a.out/(sid+".json"), {"id": gid, "sites": sites, "rows": rows, "paired_bounds": bounds})
            all_rows.extend(rows)
        save(a.out/"summary.json", {m: {k: sum(r[m][k] for r in all_rows) for k in all_rows[0][m]} for m in all_rows[0]})
    finally:
        renderer.delete()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("body","config","camera-protocol","study","targets","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--yaw",type=int,choices=(0,90,180,270),default=0)
    run(p.parse_args())
