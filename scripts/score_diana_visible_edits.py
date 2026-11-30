"""Compare registered edited garments through unlabeled calibrated depth and silhouette observations."""
import argparse
import json
import os
from itertools import permutations
from pathlib import Path

import numpy as np
import pyrender
import trimesh

from drape_diana_bodice import assemble


SIZE = 768
SEEDS = (101,211,307)
OFFSETS = ((0,0),(0,1),(0,-1),(1,0),(-1,0))


def camera(center, side):
    pose = np.eye(4)
    if side:
        pose[:3,:3] = [[0,0,1],[0,1,0],[-1,0,0]]
    pose[:3,3] = center + 2*pose[:3,2]
    scene = pyrender.Scene()
    scene.add(pyrender.PerspectiveCamera(yfov=2*np.arctan(SIZE/2000),znear=.2,zfar=5),pose=pose)
    return scene,pose


def render(renderer, scene, vertices, faces):
    mesh = trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    node = scene.add(pyrender.Mesh.from_trimesh(mesh,smooth=False))
    try:
        depth = renderer.render(scene,flags=pyrender.RenderFlags.DEPTH_ONLY | pyrender.RenderFlags.SKIP_CULL_FACES)
        return depth * 1000
    finally:
        scene.remove_node(node)


def calibration(renderer, scene, pose):
    xy = np.array([[-.05,-.05],[.05,-.05],[.05,.05],[-.05,.05]])
    for distance in (1.75,2.25):
        plane = np.column_stack([xy,np.full(4,-distance)]) @ pose[:3,:3].T + pose[:3,3]
        z = render(renderer,scene,plane,[[0,1,2],[0,2,3]])
        np.testing.assert_allclose(z[SIZE//2,SIZE//2],1000*distance,atol=.05)
        assert abs(np.count_nonzero(z[SIZE//2]) - 100/distance) < 2


def scores(obs, refs):
    visible = obs>0
    support = visible | (refs[0]>0) | (refs[1]>0)
    scores_by_ref = []
    for ref in refs:
        ref_mask = ref>0
        overlap = visible & ref_mask
        missing = np.count_nonzero(visible ^ ref_mask)
        a,b = obs[overlap],ref[overlap]
        errors = [missing / np.count_nonzero(visible | ref_mask)]
        for quantum in (0,5):
            diff = np.abs(a-b) if quantum==0 else quantum*np.abs(np.rint(a/quantum)-np.rint(b/quantum))
            errors.append((np.minimum(diff,50).sum(dtype=float)+50*missing)/np.count_nonzero(support))
        scores_by_ref.append(errors)
    return np.array(scores_by_ref)


def retrieve(images):
    rows = []
    metrics = ("silhouette","depth","depth_5mm")
    for i,j in permutations(SEEDS,2):
        refs = [images["target"+t,j] for t in "AB"]
        for name in ("targetA","targetB","decodedA","decodedB","geometryOnly"):
            image = images[name,i]
            cube = np.asarray([scores(np.roll(image,(dy,dx),axis=(0,1)),refs) for dy,dx in OFFSETS])
            for t,tag in enumerate("AB"):
                if name=="target"+"AB"[1-t]:
                    continue
                method = ("native" if name.startswith("target") else "common" if name=="geometryOnly"
                          else "decoded" if name=="decoded"+tag else "swapped")
                for k,metric in enumerate(metrics):
                    margin = cube[:,1-t,k]-cube[:,t,k]
                    rows.append(dict(seed=i,reference_seed=j,history=tag,method=method,metric=metric,
                                     error=float(cube[0,t,k]),margin=float(margin[0]),
                                     worst_margin=float(margin.min())))
    return rows


def run(root, patches=False):
    if os.environ.get("PYOPENGL_PLATFORM")!="osmesa":
        raise ValueError("use the pinned software renderer")
    factory,_,_,_ = assemble(json.loads((root/"input.json").read_text()),1)
    mesh = factory("source")
    center = (mesh.x.min(axis=0)+mesh.x.max(axis=0))/2000
    renderer = pyrender.OffscreenRenderer(SIZE,SIZE)
    results = {}
    try:
        for view in ("front","side"):
            scene,pose = camera(center,view=="side")
            calibration(renderer,scene,pose)
            for key in ("xyz","late_xyz"):
                images = {}
                for name in ("targetA","targetB","decodedA","decodedB","geometryOnly"):
                    for seed in SEEDS:
                        with np.load(root/"free-ccd-local"/f"{name}-{seed}.npz") as data:
                            row = json.loads(str(data["row"]))
                            if row["outcome"]!="static" or row["final_pairs"] or row["max_seam_mm"]>=.001:
                                raise ValueError("input outside the valid paired cohort")
                            surface = render(renderer,scene,data[key]/1000,mesh.faces)
                        if not np.any(surface) or np.any(surface[:2]) or np.any(surface[-2:]) or np.any(surface[:,:2]) or np.any(surface[:,-2:]):
                            raise ValueError("empty or clipped view")
                        images[name,seed] = surface
                if patches:
                    from diana_visible_patch import evaluate
                    results[view+"_"+key] = evaluate(images)
                else:
                    ys,xs = np.where(np.logical_or.reduce([im>0 for im in images.values()]))
                    limits = np.s_[ys.min()-2:ys.max()+3,xs.min()-2:xs.max()+3]
                    results[view+"_"+key] = retrieve({k:v[limits] for k,v in images.items()})
    finally:
        renderer.delete()
    out = "visible_edit_patches.json" if patches else "visible_edits.json"
    (root/out).write_text(json.dumps(results,allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--patches",action="store_true")
    args=p.parse_args()
    run(args.root,args.patches)
