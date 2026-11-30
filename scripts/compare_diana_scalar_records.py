"""Compare executable construction records with fixed-width nominal parameter bins."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np


TAGS = ("0.96-narrowArm","1.04-deepChest","1.015-wideArm","1.055-deepChest")


def load_body(root,tag):
    def read(stem):
        return json.loads((root/f"{stem}-{tag}.json").read_text())
    source, table, book = (read(s) for s in ("reference-cells","history-coding-table","history-codebook"))
    assert table["archive"] == book["archive"] and len(source["cells"]) == len(table["cells"])
    return dict(cells=[(c["lo"],c["hi"],v["id"]) for c,v in zip(source["cells"],table["cells"])],
                loss=np.array(table["losses"]), test=table["midpoints"], direct=book["direct"])


def uniform(n):
    return [(float(b),False) for b in np.linspace(20,80,n+1)[1:-1]]+[(80.,True)]


def matches(x,upper):
    return x<upper[0] or (x==upper[0] and upper[1])


def fit_ordered(bodies):
    edges=sorted({x for b in bodies for lo,hi,_ in b["cells"] for x in (lo,hi)})
    # The common refinement contains exact boundaries and open intervals separately.
    slices=[]
    for i,t in enumerate(edges):
        slices.append((t,t,t))
        if i+1<len(edges):
            mid=(t+edges[i+1])/2
            if not t<mid<edges[i+1]:
                raise ValueError("indistinguishable floating-point archive boundaries")
            slices.append((t,edges[i+1],mid))
    feasible=[np.ones(len(b["loss"]),dtype=bool) for b in bodies]
    bounds=[]
    for lo,hi,query in slices:
        compatible=[]
        for b in bodies:
            h=next(h for a,z,h in b["cells"] if a==z==query or a<query<z)
            compatible.append(b["loss"][h]<=3.)
        remaining=[prev&cur for prev,cur in zip(feasible,compatible)]
        if all(s.any() for s in remaining):
            feasible=remaining
        else:
            # If the new item is open its left endpoint still belongs to the preceding bin.
            bounds.append((lo,hi>lo))
            feasible=compatible
    return bounds+[(80.,True)]


def score(body,bounds):
    lo=20.
    bins=[]
    for upper in bounds:
        hi,closed=upper
        hs=set()
        for a,z,h in body["cells"]:
            if a==z:
                if (not bins or not matches(a,bounds[len(bins)-1])) and matches(a,upper):
                    hs.add(h)
            elif max(lo,a)<min(hi,z) or (hi==lo and closed and a<hi<z):
                hs.add(h)
        assert hs
        radii=body["loss"][sorted(hs)].max(axis=0)
        c=int(np.argmin(radii))
        bins.append((c,float(radii[c])))
        lo=hi
    errors=[]
    for t in body["test"]:
        i=next(i for i,u in enumerate(bounds) if matches(t["step"],u))
        errors.append(body["loss"][t["id"],bins[i][0]])
    return max(r for _,r in bins), sum(e<=3 for e in errors)


def run(root):
    bodies=[load_body(root,t) for t in TAGS]
    shared=fit_ordered(bodies[:2])
    for tag,b in zip(TAGS,bodies):
        direct=b["direct"]
        k=direct["alphabet"]
        single=fit_ordered([b])
        assert score(b,single)[0]<=3 and len(single)>=k
        n=1
        while n<=256 and score(b,uniform(n))[0]>3:
            n+=1
        scalar=[("uniform_same_states",uniform(k)),("uniform_same_bits",uniform(2**direct["bits"])),
                ("ordered_per_body",single),("two_body_thresholds",shared)]
        if n<=256:
            scalar.append(("first_passing_uniform",uniform(n)))
        else:
            scalar.append(("uniform_none_passed_through_256",uniform(256)))
        def record(method,states,radius,passed):
            return (tag,method,states,math.ceil(math.log2(states)),radius,passed,len(b["test"]))
        yield record("direct",k,direct["radius_mm"],len(b["test"]))
        for method,bounds in scalar:
            radius,passed=score(b,bounds)
            yield record(method,len(bounds),radius,passed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    w=csv.writer(sys.stdout,lineterminator="\n")
    w.writerow(("body","method","states","fixed_bits","archive_worst_mm","passing_settings","total_settings"))
    w.writerows(run(p.parse_args().root))
