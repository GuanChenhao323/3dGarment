"""Separate sleeve translation, changes in cross-sectional shape, and mesh dependence."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from drape_diana_fixture import make_mesh
from sewable.pipeline.xpbd import count_self_intersections


def rms(x):
    return float(np.sqrt(np.mean(np.sum(x*x, axis=-1))))


def compare(a,b):
    a,b=a[1:,:-1],b[1:,:-1]
    delta=a-b
    centered=delta-delta.mean(axis=1,keepdims=True)
    return {"mean_mm":float(np.linalg.norm(delta,axis=-1).mean()),"rms_mm":rms(delta),
            "center_motion_rms_mm":rms(delta.mean(axis=1)),"within_ring_rms_mm":rms(centered),
            "wrist_center_y_mm":float(delta[-1,:,1].mean())}


def audit(designs,root,seeds):
    arrays, grids={},{}
    names=["source","targetA","targetB","decodedA","decodedB"]
    for folder,fine in [("coarse",1),("fine",2)]:
        quality={}
        for name in names:
            mesh,ids=make_mesh(designs[name],fine)
            # Node identity for physical adjacency includes both sides of the sewn underarm.
            nodes=np.arange(mesh.n_vertices)
            nodes[ids[:,-1]]=ids[:,0]
            ed=mesh.edges()
            flat_lengths=np.linalg.norm(mesh.rest_2d[ed[:,0]]-mesh.rest_2d[ed[:,1]],axis=1)
            for seed in seeds:
                with np.load(root/folder/f"{name}-{seed}.npz") as x:
                    points=x["xyz"]; assert int(x["fine"])==fine and bool(x["settled"])
                arrays[folder,name,seed]=points
                xyz=points.reshape(-1,3)
                lengths=np.linalg.norm(xyz[ed[:,0]]-xyz[ed[:,1]],axis=1)
                quality[f"{name}-{seed}"]={
                    "intersecting_edges":int(count_self_intersections(xyz,mesh.faces,nodes)),
                    "p95_absolute_edge_strain":float(np.percentile(np.abs(lengths/flat_lengths-1),95))}
        pairs={}
        for a,b in [("targetA","targetB"),("targetA","decodedA"),("targetB","decodedB"),
                    ("targetA","source"),("targetB","source"),("targetA","targetA"),("targetB","targetB")]:
            pairs[a+"/"+b]=[compare(arrays[folder,a,i],arrays[folder,b,j])
                             for i,j in product(seeds,repeat=2) if i!=j]
        grids[folder]={"quality":quality,"pairs":pairs}
    grid_change={name:[compare(arrays["coarse",name,i],arrays["fine",name,i][::2,::2]) for i in seeds]
                 for name in names}
    response_change=[]
    for i,j in product(seeds,repeat=2):
        if i!=j:
            coarse=arrays["coarse","targetA",i]-arrays["coarse","targetB",j]
            fine=(arrays["fine","targetA",i]-arrays["fine","targetB",j])[::2,::2]
            response_change.append(compare(coarse,fine))
    return {"grids":grids,"grid_change":grid_change,"target_response_grid_change":response_change}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    designs=json.loads((a.root/"fixture-input.json").read_text())["designs"]
    result=audit(designs,a.root,[101,211,307])
    (a.root/"mesh_audit.json").write_text(json.dumps(result,indent=2))
