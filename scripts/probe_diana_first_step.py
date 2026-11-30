"""Ablate initial material relaxation, point jitter and collision response at fixed physical substep."""
import argparse
from itertools import product
import json
from pathlib import Path

from igl.copyleft.cgal import remesh_self_intersections
import numpy as np

from drape_diana_bodice import assemble
from sewable.pipeline.xpbd import XPBDConfig, build_constraints, simulate


def run(root):
    factory,pins,_,_=assemble(json.loads((root/"input.json").read_text()),1)
    variants={"full":{},"no_jitter":{"jitter_mm":0.},"no_contact":{"self_collision":False},
              "soft_material":{"stretch_compliance":1e12,"shear_compliance":1e12,"bend_compliance":1e12},
              "soft_no_contact":{"stretch_compliance":1e12,"shear_compliance":1e12,
                                 "bend_compliance":1e12,"self_collision":False}}
    results=[]
    for target in ["targetA","targetB"]:
        mesh=factory(target)
        for substeps,(name,change) in product([1,10],variants.items()):
            settings=dict(backend="warp",fabric="cotton",seed=101,jitter_mm=1.,damping=6.,
                          static_consecutive=12,iterations=1,closed_seams=True,frame_cap=1,time_cap_s=180,
                          substeps=substeps,fps=600./substeps)
            cfg=XPBDConfig(**dict(settings,**change))
            cs=build_constraints(mesh,cfg,pins["free"])
            sim=simulate(mesh,None,cfg,pinned=pins["free"])
            x=sim.final
            np.testing.assert_allclose(x,x[cs.node],atol=.001,rtol=0)
            _,_,pairs,_,_=remesh_self_intersections(np.asarray(x,dtype=float),cs.node[mesh.faces].astype(np.int64),detect_only=True)
            results.append({"target":target,"substeps":substeps,"ablation":name,"intersecting_faces":len(pairs),
                            "mean_motion_mm":float(np.linalg.norm(x-mesh.x,axis=1).mean())})
    (root/"first_step_ablation.json").write_text(json.dumps(results,indent=2))
    for n in variants:
        print(root.name,n,[(r["substeps"],r["target"],r["intersecting_faces"]) for r in results if r["ablation"]==n])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
