"""Hang an edited native Diana sleeve from a fixed, notch-registered circular armhole."""

import argparse
import hashlib
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np

from sewable.pipeline.mesh import GarmentMesh
from sewable.pipeline.xpbd import XPBDConfig, simulate


def make_mesh(design, fine, placement=None, crown_fraction=None):
    # The ring arc between successive notches is the corresponding native bodice interval.
    counts = np.array([8, 16, 8]) * fine
    axial = 24 * fine
    pts = np.asarray(design["points"])
    cap = np.concatenate([
        pts[2 + 65*i:2 + 65*(i+1):64//n][:(n if i < 2 else n+1)]
        for i, n in enumerate(counts)
    ])
    if crown_fraction is not None:
        n=counts[1]
        front=int(round(n*crown_fraction))
        assert 0 < front < n
        u=np.r_[np.linspace(0,crown_fraction,front,endpoint=False),np.linspace(crown_fraction,1,n-front+1)]
        crown=pts[67:132]
        cap[counts[0]:counts[0]+n+1]=np.column_stack([
            np.interp(u,np.linspace(0,1,len(crown)),c) for c in crown.T])
    widths = (cap[:, 0] - cap[0, 0]) / (cap[-1, 0] - cap[0, 0])
    if np.diff(widths).min() <= 0:
        raise ValueError("Cap cannot be meshed by transverse interpolation")
    wrist = (1-widths[:, None])*pts[1] + widths[:, None]*pts[0]
    t = np.linspace(0, 1, axial+1)[:, None, None]
    rest = (1-t)*cap + t*wrist
    ids = np.arange(rest.shape[0]*rest.shape[1]).reshape(rest.shape[:2])
    a,b,c,d = ids[:-1,:-1], ids[:-1,1:], ids[1:,:-1], ids[1:,1:]
    faces = np.concatenate([np.stack([a,c,b],-1).reshape(-1,3), np.stack([b,c,d],-1).reshape(-1,3)])
    flat = rest.reshape(-1,2)
    edges = flat[faces[:,1:]]-flat[faces[:,0,None]]
    assert np.all(edges[:,0,0]*edges[:,1,1]-edges[:,0,1]*edges[:,1,0] > 0)
    intervals = np.asarray(design["bodyIntervals"])
    limits = np.r_[0, np.cumsum(intervals)]
    arc = np.r_[np.concatenate([np.linspace(limits[i],limits[i+1],n,endpoint=False)
                                for i,n in enumerate(counts)]), limits[-1]]
    angle = 2*np.pi*arc/limits[-1]
    radius = limits[-1]/(2*np.pi)
    tilt = np.deg2rad(45)
    ring = radius*np.column_stack([np.sin(angle), -np.cos(angle)*np.sin(tilt), np.cos(angle)*np.cos(tilt)])
    wrist_radius = abs(pts[1,0]-pts[0,0])/(2*np.pi)
    theta = widths*2*np.pi
    bottom = np.column_stack([wrist_radius*np.sin(theta), np.full_like(theta,cap[0,1]+ring[0,1]),
                              wrist_radius*np.cos(theta)])
    initial = (1-t)*ring + t*bottom
    if placement is not None:
        reference=np.asarray(placement).reshape(initial.shape)
        np.testing.assert_allclose(initial[0],reference[0],rtol=0,atol=1e-9)
        initial=reference
    pairs = np.stack([ids[:,0],ids[:,-1]],axis=1)
    mesh = GarmentMesh(["sleeve"],flat,np.zeros(len(flat),int),faces,np.zeros(len(faces),int),
                       {},{},[pairs],[(("sleeve",0),("sleeve",1),True)],x=initial.reshape(-1,3))
    return mesh, ids


def run(data, out, fine, backend, seeds, iterations, common_placement):
    data_hash = hashlib.sha256(data.read_bytes()).hexdigest()
    designs = json.loads(data.read_text())["designs"]
    placement=make_mesh(designs["source"],fine)[0].x if common_placement else None
    out.mkdir(parents=True,exist_ok=True)
    for seed,name in product(seeds,designs):
        dst = out/f"{name}-{seed}.npz"
        if dst.exists():
            with np.load(dst) as x:
                assert (str(x["data"]), int(x["fine"]), str(x["backend"])) == (data_hash,fine,backend)
                assert int(x.get("iterations",1)) == iterations
                assert bool(x.get("common_placement",False)) == common_placement
            continue
        mesh,ids = make_mesh(designs[name],fine,placement)
        cfg = XPBDConfig(backend=backend, fabric="cotton",seed=seed,jitter_mm=1.,frame_cap=600,
                         time_cap_s=180,damping=6.,static_consecutive=12,record_every=120,iterations=iterations)
        r = simulate(mesh,None,cfg,pinned=ids[0].tolist())
        assert np.isfinite(r.final).all()
        pin = np.max(np.linalg.norm(r.final[ids[0]]-mesh.x[ids[0]],axis=1))
        assert pin < 0.001
        # Keep the realisation even when the solver reaches its cap or the side seam gapes.
        with dst.with_suffix(".partial").open("wb") as f:
            np.savez_compressed(f,xyz=r.final[ids],data=data_hash,fine=fine,backend=backend,
                                frames=r.frames_simulated,settled=r.converged,gap=max(r.seam_alignment_max_mm),
                                iterations=iterations,common_placement=common_placement)
        dst.with_suffix(".partial").replace(dst)
        print(name,seed,r.frames_simulated,r.converged,round(max(r.seam_alignment_max_mm),3),flush=True)


def score(out,seeds):
    names = ["source","targetA","targetB","decodedA","decodedB"]
    xyz,quality = {},{}
    for n,s in product(names,seeds):
        with np.load(out/f"{n}-{s}.npz") as x:
            # Omit the pinned ring and the duplicated side-seam vertex.
            xyz[n,s]=x["xyz"][1:,:-1]
            quality[f"{n}-{s}"]={"settled":bool(x["settled"]),"gap_mm":float(x["gap"]),"frames":int(x["frames"])}
    def error(a,b):
        return float(np.linalg.norm(a-b,axis=-1).mean())
    repeats={n:[error(xyz[n,i],xyz[n,j]) for i,j in combinations(seeds,2)] for n in names}
    def distances(n,m):
        return [error(xyz[n,i],xyz[m,j]) for i,j in product(seeds,repeat=2) if i!=j]
    pairs={a+"/"+b:distances(a,b) for a,b in combinations(names,2)}
    retrieval=[]
    for tag,i,j in product("AB",seeds,seeds):
        if i==j:
            continue
        q=xyz["decoded"+tag,i]
        retrieval.append({"tag":tag,"query_seed":i,"ref_seed":j,
                          "correct_mm":error(q,xyz["target"+tag,j]),
                          "swapped_mm":error(q,xyz["target"+("B" if tag=="A" else "A"),j])})
    return {"quality":quality,"within_mm":repeats,"across_mm":pairs,"retrieval":retrieval}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--fine",type=int,choices=[1,2],default=1)
    p.add_argument("--backend",choices=["numpy","warp"],default="warp")
    p.add_argument("--iterations",type=int,choices=[1,4],default=1)
    p.add_argument("--common-placement",action="store_true")
    p.add_argument("--seeds",type=int,nargs="+",default=[101,211,307])
    args=p.parse_args()
    run(args.input,args.out,args.fine,args.backend,args.seeds,args.iterations,args.common_placement)
    (args.out/"scores.json").write_text(json.dumps(score(args.out,args.seeds),indent=2))
