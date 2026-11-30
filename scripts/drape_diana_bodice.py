"""Assemble both native sleeves on unfolded front and back panels of a shoulder-supported Diana top."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from drape_diana_fixture import make_mesh
from sewable.pipeline.mesh import GarmentMesh, triangulate_loop
from sewable.pipeline.xpbd import XPBDConfig, build_constraints, count_self_intersections, simulate


def paths(piece):
    ops=piece["seam"]
    assert [o[0] for o in ops]==["move","line","curve","curve","curve","curve","curve","line","curve","line"]
    cur=np.array(ops[0][1])
    arcs=[]
    for op in ops[1:]:
        end=np.array(op[1])
        if op[0]=="curve":
            t=np.linspace(0,1,257)[:,None]
            v=(1-t)**3*cur+3*t*(1-t)**2*op[2]+3*t*t*(1-t)*op[3]+t**3*end
        else:
            v=np.stack([cur,end])
        arcs.append(v)
        cur=end
    def join(i,j):
        return np.vstack([arcs[i],arcs[j][1:]])
    notches={k:xy for k,_,xy,_ in piece["notches"]}
    np.testing.assert_allclose(arcs[4][-1],notches["armholePitchNotch"])
    np.testing.assert_allclose(arcs[6][-1],notches["shoulderSeamEndNotch"])
    return [arcs[0],join(1,2),join(3,4),arcs[5],arcs[6],arcs[7]]


def arclen(v):
    return np.r_[0.,np.cumsum(np.linalg.norm(np.diff(v,axis=0),axis=1))]


def body_panel(arcs,upper_n,fine,side):
    counts=[12*fine,26*fine,8*fine,upper_n,4*fine,14*fine]
    samples=[]
    for v,n in zip(arcs,counts,strict=True):
        s=arclen(v)
        samples.append(np.column_stack([np.interp(np.linspace(0,s[-1],n+1),s,c) for c in v.T]))
    half=np.vstack([v[:-1] for v in samples]+[samples[-1][-1:]])
    m=len(half)-1
    assert np.max(abs(half[[0,-1],0]))<1e-7
    half[[0,-1],0]=0
    contour=np.vstack([half,half[-2:0:-1]*[-1,1]])*[1,-1]
    rest,faces,_=triangulate_loop(contour,16/fine,use_triangle=False)
    markers={}
    for k,(start,n) in enumerate(zip(np.r_[0,np.cumsum(counts)[:-1]],counts,strict=True)):
        idx=np.arange(start,start+n+1)
        for hand in [1,-1]:
            markers[hand,k]=idx if hand==1 else (-idx)%(2*m)
    x,y=rest.T
    width=arcs[0][-1,0]
    init=np.column_stack([.8*x,y,side*(width*.32)*(1-np.minimum(abs(x)/width,1.)**2)])
    return rest,faces,markers,init,len(contour)


def extend(rest,faces,base,boundary,count):
    """Extend only the change to the wrapped resting pose into the panel interior."""
    n=len(rest)
    e=np.unique(np.sort(np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[0,2]]]),axis=1),axis=0)
    e=np.vstack([e,e[:,::-1]])
    a=coo_matrix((np.ones(len(e)),e.T),shape=(n,n)).tocsr()
    lap=diags(np.asarray(a.sum(axis=1)).ravel())-a
    delta=boundary-base[:count]
    return np.vstack([boundary,base[count:]+spsolve(lap[count:,count:].tocsc(),-lap[count:,:count]@delta)])


def assemble(data,fine):
    pieces={p["part"]:paths(p) for p in data["bodice"]}
    front,back=[pieces["diana."+n] for n in ("front","back")]
    native=data["designs"]["source"]
    spans=np.array([arclen(front[3])[-1],arclen(back[3])[-1]])
    np.testing.assert_allclose([arclen(front[2])[-1],sum(spans),arclen(back[2])[-1]],native["bodyIntervals"],atol=.1)
    fraction=spans[0]/sum(spans)
    nfront=round(16*fine*fraction)
    panels=[body_panel(front,nfront,fine,1),body_panel(back,16*fine-nfront,fine,-1)]
    rest=[p[0] for p in panels]
    faces=[p[1] for p in panels]
    marks=[p[2] for p in panels]
    bounds=[p[3][:p[4]].copy() for p in panels]
    offset=len(rest[0])
    seams=[]; anchor=[]; rings={}
    for hand in [1,-1]:
        for k in [1,4]:  # side and shoulder
            f,b=[m[hand,k] for m in marks]
            mid=.5*(bounds[0][f]+bounds[1][b]);mid[:,2]=0
            bounds[0][f]=mid; bounds[1][b]=mid
            seams.append(np.column_stack([f,b+offset]))
            if k==4:
                # Hold only the inner quarter of each shoulder seam, on both panels.
                anchor.extend(f[-(fine+1):]);anchor.extend(b[-(fine+1):]+offset)
        chain=[]
        for j,arcs in enumerate([front,back]):
            lo,hi=[marks[j][hand,k] for k in [2,3]]
            c=np.r_[lo,hi[1:]]
            lens=[arclen(arcs[k])[-1] for k in [2,3]]
            s=np.r_[np.linspace(0,lens[0],len(lo)),lens[0]+np.linspace(0,lens[1],len(hi))[1:]]
            bounds[j][c,2]=(1-2*j)*(.105*sum(native["bodyIntervals"]))*np.sin(np.pi*s/s[-1])
            chain.append(c+(offset if j else 0))
        rings[hand]=np.r_[chain[0],chain[1][-2::-1]]
    body_xyz=np.vstack([extend(p[0],p[1],p[3],b,p[4]) for p,b in zip(panels,bounds,strict=True)])
    # The ring includes front and back copies of the sewn underarm, and one shoulder vertex.
    src,grid=make_mesh(native,fine,crown_fraction=fraction)
    torso_n=len(body_xyz)
    wrist_radius=np.ptp(src.rest_2d[grid[-1],0])/(2*np.pi)
    phi=np.linspace(0,2*np.pi,grid.shape[1])
    t=np.linspace(0,1,len(grid))[:,None,None]
    pose=[body_xyz]; caps=[]; wrists=[]
    for i,hand in enumerate([1,-1]):
        ring=body_xyz[rings[hand]]
        cuff=np.column_stack([hand*(abs(ring[:,0]).max()+wrist_radius*(1.3-np.cos(phi))),
                              np.full_like(phi,ring[0,1]+src.rest_2d[grid[0,0],1]),wrist_radius*np.sin(phi)])
        sleeve=(1-t)*ring+t*cuff
        pose.append(sleeve.reshape(-1,3))
        ix=grid+torso_n+i*len(src.rest_2d)
        seams.extend([np.column_stack([ix[0],rings[hand]]),np.column_stack([ix[:,0],ix[:,-1]])])
        caps.append(ix[0,:-1]);wrists.append(ix[-1,:-1])
    panels_ids=np.repeat(np.arange(4),[len(r) for r in rest]+[len(src.rest_2d)]*2)
    face_ids=np.repeat(np.arange(4),[len(f) for f in faces]+[len(src.faces)]*2)
    # Front and back outlines have the same 2D orientation but face opposite ways in space.
    all_faces=np.vstack([faces[0],faces[1]+offset,src.faces+torso_n,src.faces+torso_n+len(src.rest_2d)])
    xyz=np.vstack(pose)
    assert max(np.linalg.norm(xyz[p[:,0]]-xyz[p[:,1]],axis=1).max() for p in seams)<1e-6
    pins={"free":sorted(set(anchor)),"fixed":sorted(set(np.concatenate([anchor,*caps,*rings.values()])))}
    def mesh_for(name):
        slee,_=make_mesh(data["designs"][name],fine,crown_fraction=fraction)
        return GarmentMesh(["front","back","sleeve_R","sleeve_L"],np.vstack([*rest,slee.rest_2d,slee.rest_2d]),
                           panels_ids,all_faces,face_ids,{},{},seams,[],x=xyz.copy())
    return mesh_for,pins,np.array(caps),np.array(wrists)


def run(a):
    raw=a.input.read_bytes(); data=json.loads(raw)
    mesh_for,pins,caps,wrists=assemble(data,a.fine)
    initial=mesh_for("source")
    adjacency=build_constraints(initial,XPBDConfig(),pins[a.support]).node
    initial_hits=count_self_intersections(initial.x,initial.faces,adjacency)
    a.out.mkdir(parents=True,exist_ok=True)
    protocol={"input":sha256(raw).hexdigest(),"fine":a.fine,"iterations":a.iterations,
              "source":sha256(Path(__file__).read_bytes()).hexdigest(),"support":a.support,
              "initial_crossing_edges":initial_hits,"pinned_vertices":len(pins[a.support]),
              "vertices":initial.n_vertices,"faces":initial.n_faces}
    protocol["closed_seams"]=a.closed_seams
    protocol["material_ramp_frames"]=a.material_ramp
    meta=a.out/"protocol.json"
    if meta.exists() and json.loads(meta.read_text())!=protocol:
        raise ValueError("Saved assembly belongs to another protocol")
    meta.write_text(json.dumps(protocol))
    for seed,name in product(a.seeds,a.designs or data["designs"]):
        dst=a.out/f"{name}-{seed}.npz"
        if dst.exists():
            continue
        mesh=mesh_for(name)
        cfg=XPBDConfig(backend="warp",fabric="cotton",seed=seed,jitter_mm=1.,damping=6.,
                       frame_cap=600,time_cap_s=180,static_consecutive=12,iterations=a.iterations,
                       closed_seams=a.closed_seams,material_ramp_frames=a.material_ramp)
        sim=simulate(mesh,None,cfg,pinned=pins[a.support])
        x=sim.final
        assert np.isfinite(x).all()
        np.testing.assert_allclose(x[pins[a.support]],mesh.x[pins[a.support]],rtol=0,atol=.001)
        with dst.with_suffix(".partial").open("wb") as f:
            np.savez_compressed(f,xyz=x,cuff=x[wrists].mean(axis=1),cap=x[caps].mean(axis=1),
                                frames=sim.frames_simulated,settled=sim.converged,gaps=sim.seam_alignment_max_mm,
                                crossings=sim.penetration["self_intersecting_edges"])
        dst.with_suffix(".partial").replace(dst)
        print(name,seed,sim.frames_simulated,sim.converged,sim.penetration["self_intersecting_edges"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--support",choices=["fixed","free"],required=True)
    p.add_argument("--fine",type=int,choices=[1,2],default=1)
    p.add_argument("--iterations",type=int,choices=[1,4],default=1)
    p.add_argument("--closed-seams",action="store_true")
    p.add_argument("--material-ramp",type=int,choices=[0,40],default=0)
    p.add_argument("--seeds",type=int,nargs="+",default=[101,211,307])
    p.add_argument("--designs",nargs="+",choices=["source","targetA","targetB","decodedA","decodedB","geometryOnly"])
    run(p.parse_args())
