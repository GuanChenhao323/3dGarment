"""Locate the first sampled crossing in the original free-armhole, closed-seam simulation."""
import argparse
from collections import Counter
import json
from pathlib import Path

from igl.copyleft.cgal import remesh_self_intersections
import numpy as np

from drape_diana_bodice import assemble
from sewable.pipeline.xpbd import XPBDConfig, build_constraints, closed_seam_groups, simulate


def trace(root,ramp):
    data=json.loads((root/"input.json").read_text())
    factory,pins,cap,wrist=assemble(data,1)
    rows={}
    for name in ["targetA","targetB"]:
        m=factory(name)
        cfg=XPBDConfig(backend="warp",fabric="cotton",seed=101,jitter_mm=1.,damping=6.,
                       frame_cap=600,time_cap_s=180,static_consecutive=12,iterations=1,closed_seams=True,
                       material_ramp_frames=ramp)
        cs=build_constraints(m,cfg,pins["free"])
        faces=cs.node[m.faces].astype(np.int64)
        def check(x):
            _,_,pairs,_,_=remesh_self_intersections(np.array(x,dtype=float),faces,detect_only=True)
            by=Counter()
            for a,b in pairs:
                by["/".join(sorted(m.panel_names[j] for j in m.face_panel[[a,b]]))]+=1
            return dict(by)
        # The perturbed input has duplicate seam copies; inspect its mass-projected version separately.
        x=(cs.x0+np.random.default_rng(101).normal(0,.001,cs.x0.shape)*(cs.inv_mass>0)[:,None]).astype("f").astype(float)*1000
        ids,off,w=closed_seam_groups(cs)
        x[ids]=np.repeat(np.add.reduceat(x[ids]*w[:,None],off[:-1],axis=0),np.diff(off),axis=0)
        row={"input":check(m.x),"perturbed_projected":check(x),"first":None}
        def capture(frame,x,info):
            np.testing.assert_allclose(x,x[cs.node],atol=.001,rtol=0)
            pairs=check(x)
            if pairs:
                row["first"]={"frame":frame,"pairs":pairs,
                              "cap_y":float(x[cap][:,:,1].mean()),"cuff_y":float(x[wrist][:,:,1].mean())}
            return bool(pairs)
        sim=simulate(m,None,cfg,pinned=pins["free"],callback=capture)
        row.update(frames=sim.frames_simulated,zero_gravity_frames=cfg.zero_gravity_frames)
        rows[name]=row
    dst="first_contact.json" if not ramp else f"first_contact_ramp{ramp}.json"
    (root/dst).write_text(json.dumps(rows,indent=2))
    print(root.name,rows,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--material-ramp",type=int,choices=[0,40],default=0)
    args=p.parse_args()
    trace(args.root,args.material_ramp)
