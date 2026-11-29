"""Can a single visible cloth depth view disambiguate two sources of one known fault?"""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import trimesh
import yaml
from compare_drape_surfaces import read_surface
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from scipy.spatial import cKDTree
from score_cap_local_luminance import calibrated_scene
from score_cap_local_surfaces import cap_sites
from test_visible_cap_scan import backproject, distances


def run(a):
    import pyrender

    proto = read(a.drapes / "protocol.json")
    certified = read(a.drapes / "summary.json")
    gid = proto["id"]
    sid = gid.split("__")[-1]
    native = proto.get("native_candidate", "released_cut" if proto.get("supplied_native_cut") else "distal")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "protocol.json", {"source": digest(Path(__file__)), "simulations": digest(a.drapes / "summary.json"),
                "body": digest(a.body), "config": digest(a.config), "views": [0,180], "points": 2000,
                "depth_quantization_mm": [0,5], "support_mm": 50, "mask": "cloth in front of the calibrated avatar"})
    release = a.dataset.joinpath(*gid.split("__"), sid + "_sim.ply")
    if digest(release) != proto["observation"]:
        raise ValueError("Release target changed")
    meshes, sites = {"release": read_surface(release, 10)}, {}
    for key in (native, "fallback"):
        spec = a.drapes / key / (sid + "_specification.json")
        for j in range(2):
            r = read(a.drapes / key / str(j) / "result.json")
            if r["protocol"]["spec"] != digest(spec) or r["protocol"]["repeat"] != j:
                raise ValueError("Different candidate or simulation repeat")
            if r.get("failure"):
                continue
            m = Path(r["drape"]["final_mesh"])
            meshes[key,j] = read_surface(m, 10)
            sites[key,j] = cap_sites(m, sid, spec)[0]
    size = yaml.safe_load(a.config.read_text())["render"]["config"]["resolution"]
    material = pyrender.MetallicRoughnessMaterial(doubleSided=True)
    result = {}
    backend = os.environ.get("PYOPENGL_PLATFORM", "osmesa")
    for yaw in (0,180):
        scene, matrix, proj = calibrated_scene(a.body, a.config, yaw)
        # The upstream camera module sets EGL on import. Restore the selected rendering backend.
        os.environ["PYOPENGL_PLATFORM"] = backend
        renderer = pyrender.OffscreenRenderer(*size)
        try:
            _, avatar = renderer.render(scene)
            for target,geom in meshes.items():
                node = scene.add(pyrender.Mesh.from_trimesh(trimesh.Trimesh(vertices=geom[0]/1000, faces=geom[1],
                                 process=False), material=material))
                try:
                    _, depth = renderer.render(scene)
                finally:
                    scene.remove_node(node)
                visible = np.flatnonzero((depth > 0) & ((avatar == 0) | (depth < avatar - 1e-5)))
                seed = hashlib.sha256(f"{gid}/{target}/{yaw}".encode()).digest()[:4]
                ids = np.random.default_rng(int.from_bytes(seed,"big")).choice(visible, min(2000,len(visible)), replace=False)
                z = depth.flat[ids].astype(float)
                for j in range(2):
                    if target != "release" and target[1] == j:
                        continue
                    label = "release" if target == "release" else target[0]
                    row = result[f"{yaw}/{label}/{j}"] = {}
                    old = certified["rows"][f"{label}/{j}"]
                    if old.get("missing") or old.get("duplicate") or not len(ids):
                        row["usable"] = False
                        continue
                    tree = cKDTree(np.vstack([sites[k,j] for k in (native,"fallback")]))
                    for q in (0,5):
                        points = backproject(ids,z if q==0 else np.rint(z*1000/q)*q/1000,depth.shape,matrix,proj)
                        region = tree.query(points)[0] <= 50
                        if q == 0:
                            row["target_p95_mm"] = float(np.quantile(distances(points,geom), .95))
                        diff = distances(points, meshes["fallback",j]) - distances(points, meshes[native,j])
                        margin = float(diff[region].mean()) if region.any() else None
                        row[str(q)] = {"points":int(region.sum()), "local_mm":margin, "global_mm":float(diff.mean()),
                                       "correct":bool(margin not in (None,0) and (margin>0)==(old["truth"]==native))}
        finally:
            renderer.delete()
    record_json(a.out / "summary.json", {"id":gid, "rows":result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("drapes","dataset","body","config","out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
