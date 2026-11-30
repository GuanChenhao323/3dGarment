"""Test a larger output family with one fixed blend throughout repair and four edits."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from code_diana_ambiguous_histories import fit, readings


def geometry(record):
    points=lambda seq: np.array([[v["x"],v["y"]] for v in seq])
    return np.stack([points(s) for s in record["cap"]]),points(record["wrists"])


def features(cap,wrists):
    lengths=np.linalg.norm(np.diff(cap,axis=-2),axis=-1)
    arc=np.concatenate([np.zeros((*lengths.shape[:-1],1)),np.cumsum(lengths,axis=-1)],axis=-1)
    uniform=np.empty_like(cap)
    fraction=np.linspace(0,1,65)
    for i,j in np.ndindex(arc.shape[:2]):
        for k in range(2):
            uniform[i,j,:,k]=np.interp(fraction*arc[i,j,-1],arc[i,j],cap[i,j,:,k])
    return arc[:,:,-1],np.concatenate([uniform.reshape(-1,2),(wrists-wrists[0]).reshape(-1,2)])


def distances(lengths,points,ref_lengths,ref_points):
    arc_error=np.max(abs(ref_lengths-lengths),axis=(1,2))
    eligible=np.flatnonzero(arc_error<=3+1e-7)
    out=np.full(len(ref_points),np.inf)
    if len(eligible):
        diff=ref_points[eligible]-points
        geo=np.sqrt(np.max(np.einsum("hij,hij->hi",diff,diff),axis=1))
        out[eligible]=np.maximum(geo,arc_error[eligible])
    return out


def simple_outline(cap,wrists):
    if np.max(np.linalg.norm(cap[1:,0]-cap[:-1,-1],axis=1))>1e-7:
        return False
    p=np.concatenate([cap[0],cap[1,1:],cap[2,1:],wrists])
    p=p[np.r_[True,np.linalg.norm(np.diff(p,axis=0),axis=1)>1e-9]]
    q=np.roll(p,-1,axis=0)
    lo,hi=np.minimum(p,q),np.maximum(p,q)
    i,j=np.where(np.triu((hi[:,None]>=lo[None,:]-1e-10).all(axis=2) &
                          (hi[None,:]>=lo[:,None]-1e-10).all(axis=2),k=2))
    active=(i!=0)|(j!=len(p)-1)
    i,j=i[active],j[active]
    def side(a,b,c):
        u,v=b-a,c-a
        return u[:,0]*v[:,1]-u[:,1]*v[:,0]
    def separates(a,b,c,d):
        s,t=side(a,b,c),side(a,b,d)
        return ((s>1e-9)&(t>1e-9))|((s< -1e-9)&(t< -1e-9))
    return bool(np.all(separates(p[i],q[i],p[j],q[j])|separates(p[j],q[j],p[i],q[i])))


def run(data):
    bank={k:geometry(v) for k,v in data["geometries"].items()}
    caps=np.array([[bank[k][0] for k in seq] for seq in data["sequences"]])
    wrists=np.array([[bank[k][1] for k in seq] for seq in data["sequences"]])
    ref_lengths,ref_points=map(np.array,zip(*(features(a,b) for a,b in zip(caps,wrists))))
    n=len(caps)
    groups=defaultdict(set)
    for c in data["cells"]:
        for r in readings(c["tape"]):
            groups[r].add(c["id"])
    pairs=sorted(set().union(*(set(combinations(sorted(ids),2)) for ids in groups.values())))
    candidates=[(h,h,0.) for h in range(n)]+[(a,b,w) for a,b in pairs for w in (.25,.5,.75)]
    loss=np.empty((n,len(candidates)))
    for j,(a,b,w) in enumerate(candidates):
        l,p=features((1-w)*caps[a]+w*caps[b],(1-w)*wrists[a]+w*wrists[b])
        loss[:,j]=distances(l,p,ref_lengths,ref_points)
    native=np.array(data["losses"])
    np.testing.assert_array_equal(loss[:,:n]<=3,native<=3)
    finite=np.isfinite(loss[:,:n])
    np.testing.assert_allclose(loss[:,:n][finite],native[finite],atol=1e-7)
    options={}
    for r,ids in groups.items():
        masks={frozenset(h for h in ids if loss[h,j]<=3) for j in range(len(candidates))}
        options[r]=[m for m in sorted(masks,key=lambda s:(-len(s),sorted(s))) if m and not any(m<t for t in masks)]
    for count in range(1,n+1):
        marks=fit(options,n,count)
        if marks is not None:
            break
    centers={}
    radii={}
    for r,ids in groups.items():
        for c in set(marks[h] for h in ids):
            subset=[h for h in ids if marks[h]==c]
            err=loss[subset].max(axis=0)
            j=int(np.argmin(err))
            assert err[j]<=3
            centers[r,c]=j
            radii[r,c]=float(err[j])
    cases=[]
    checked=set()
    for query in data["midpoints"]:
        h=query["id"]
        used=[centers[int(np.floor(query["tape"]+.5))+b,marks[h]] for b in (-1,0,1)]
        for j in set(used):
            a,b,w=candidates[j]
            base=wrists[h,0].copy()
            base[:,0]+=10*np.sign(base[:,0])
            key=(tuple(base.ravel()),j)
            if key in checked:
                continue
            curve=(1-w)*caps[a]+w*caps[b]
            cw=(1-w)*wrists[a]+w*wrists[b]
            for outline,ends in zip(curve,base+(cw-cw[0])):
                if not simple_outline(outline,ends):
                    raise ValueError(f"Open or self-intersecting outline at history {h}, candidate {j}")
            checked.add(key)
        errors=loss[h,used]
        cases.append(dict(step=query["step"],max_error_mm=float(max(errors)),uses_blend=any(j>=n for j in used)))
    return dict(archive=data["archive"],body=data["shape"],scale=data["scale"],histories=n,
                candidates=len(candidates),alphabet=count,marks=marks,
                centers={f"{r}/{c}":candidates[j] for (r,c),j in centers.items()},
                worst_mm=max(radii.values()),robust=sum(c["max_error_mm"]<=3 for c in cases),
                blended_queries=sum(c["uses_blend"] for c in cases),checked_outlines=5*len(checked),queries=cases)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("geometry",type=Path)
    p.add_argument("destination",type=Path)
    args=p.parse_args()
    result=run(json.loads(args.geometry.read_text()))
    args.destination.write_text(json.dumps(result,allow_nan=False))
