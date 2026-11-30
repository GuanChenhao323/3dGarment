"""Encode a native sleeve history for decoding with an imprecise original cap measurement."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def readings(tape):
    return range(math.ceil(tape-1.5), math.floor(tape+1.5)+1)


def representatives(ids, loss, tolerance=3):
    """Discard a center only if another native center covers every history it covers."""
    masks = {frozenset(h for h in ids if loss[h,c] <= tolerance):c for c in range(len(loss))}
    return [s for s in sorted(masks, key=lambda x: (-len(x),sorted(x)))
            if s and not any(s < t for t in masks)]


def fit(allowed, n, colors):
    # One mark per history; one common representative (coverage set) per mark and reading.
    num = n*colors
    rows, cols, vals, lo, hi = [], [], [], [], []
    def add(items, lower, upper):
        for j,w in items:
            rows.append(len(lo)); cols.append(j); vals.append(w)
        lo.append(lower); hi.append(upper)
    for h in range(n):
        add([(h*colors+c,1) for c in range(colors)],1,1)
    add([(0,1)],1,1)
    for options in allowed.values():
        for c in range(colors):
            offset = num
            num += len(options)
            add([(offset+i,1) for i in range(len(options))],1,1)
            for h in sorted(set.union(*(set(x) for x in options))):
                add([(h*colors+c,1)]+[(offset+i,-1) for i,s in enumerate(options) if h in s],-np.inf,0)
    mat=coo_matrix((vals,(rows,cols)),shape=(len(lo),num)).tocsr()
    opt=milp(np.zeros(num),integrality=np.ones(num),bounds=Bounds(0,1),
             constraints=LinearConstraint(mat,lo,hi),options={"time_limit":90})
    if opt.status==2:
        return None
    if opt.status!=0:
        raise RuntimeError(f"undecided alphabet {colors}: {opt.message}")
    return np.argmax(opt.x[:n*colors].reshape(n,colors),axis=1).tolist()


def binary_minimax(groups, loss):
    thresholds=np.unique(loss)
    left, right=0,len(thresholds)-1
    while left<right:
        mid=(left+right)//2
        options={r:representatives(ids,loss,thresholds[mid]) for r,ids in groups.items()}
        if fit(options,len(loss),2) is None:
            left=mid+1
        else:
            right=mid
    radius=float(thresholds[left])
    marks=fit({r:representatives(ids,loss,radius) for r,ids in groups.items()},len(loss),2)
    assert marks is not None
    return marks,radius


def direct_record(loss):
    # With no measurement at the receiving end, select an executable covering family.
    n=len(loss)
    cover=(loss<=3).astype(float)
    opt=milp(np.ones(n),integrality=np.ones(n),bounds=Bounds(0,1),
             constraints=LinearConstraint(cover,1,np.inf),options={"mip_rel_gap":0,"time_limit":90})
    if opt.status!=0 or abs(opt.fun-opt.mip_dual_bound)>.001:
        raise RuntimeError("No exact direct-record cardinality")
    centers=np.flatnonzero(opt.x>.5)
    choices=np.argmin(loss[:,centers],axis=1)
    radius=float(loss[np.arange(n),centers[choices]].max())
    assert radius<=3
    return dict(centers=centers.tolist(),marks=choices.tolist(),radius_mm=radius,
                alphabet=len(centers),bits=int(math.ceil(math.log2(len(centers)))))


def run(data):
    loss=np.array(data["losses"])
    np.testing.assert_allclose(loss,loss.T)
    np.testing.assert_array_equal(np.diag(loss),0)
    groups=defaultdict(set)
    for cell in data["cells"]:
        for r in readings(cell["tape"]):
            groups[r].add(cell["id"])
    options={r:representatives(ids,loss) for r,ids in groups.items()}
    rejected=[]
    for size in range(1,len(loss)+1):
        marks=fit(options,len(loss),size)
        if marks is not None:
            break
        rejected.append(size)
    binary,binary_radius=binary_minimax(groups,loss)
    # A single integer reading whose compatible histories cannot be covered by
    # two native representatives independently rules out every binary code.
    witnesses=[r for r,sets in options.items() if all(a|b!=groups[r] for a in sets for b in sets)]
    reports={}
    for mode in ("none","original","binary","tape_mod_3","joint"):
        def mark(row):
            if mode=="joint":
                return marks[row["id"]]
            if mode=="binary":
                return binary[row["id"]]
            if mode=="tape_mod_3":
                return math.floor(row["tape"]+.5)%3
            return row["bit"] if mode=="original" else 0
        bins=defaultdict(set)
        for row in data["cells"]:
            for r in readings(row["tape"]):
                bins[r,mark(row)].add(row["id"])
        lookup={}
        for key,ids in bins.items():
            radii=np.max(loss[sorted(ids)],axis=0)
            center=int(np.argmin(radii))
            lookup[key]=center,float(radii[center])
        details=[]
        for row in data["midpoints"]:
            errors=[]; bounds=[]
            for bias in (-1,0,1):
                key=math.floor(row["tape"]+bias+.5),mark(row)
                center,radius=lookup[key]
                assert row["id"] in bins[key] and loss[row["id"],center]<=radius+1e-8
                errors.append(float(loss[row["id"],center])); bounds.append(radius)
            details.append(dict(step=row["step"], mark=mark(row), errors=errors, radii=bounds))
        reports[mode]=dict(worst_radius=max(x[1] for x in lookup.values()),
                           calibrated_bins=len(bins), certified_bins=sum(r<=3 for _,r in lookup.values()),
                           nominal=sum(row["errors"][1]<=3 for row in details),
                           robust=sum(max(row["errors"])<=3 for row in details),
                           robust_certified=sum(max(row["radii"])<=3 for row in details),
                           centers={f"{r}/{c}":v[0] for (r,c),v in lookup.items()},queries=details)
    assert reports["joint"]["worst_radius"]<=3
    return dict(body=data["shape"],scale=data["scale"],archive=data["archive"],histories=len(loss),
                marks=marks,binary_marks=binary,binary_minimax_mm=binary_radius,
                alphabet=size,infeasible=rejected,two_center_witnesses=witnesses,
                direct=direct_record(loss),methods=reports)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table",type=Path)
    parser.add_argument("destination",type=Path)
    args=parser.parse_args()
    result=run(json.loads(args.table.read_text()))
    args.destination.write_text(json.dumps(result,allow_nan=False))
