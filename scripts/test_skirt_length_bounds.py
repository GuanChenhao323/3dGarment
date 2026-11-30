"""Test when a measured draped hem cannot fit the shorter of two material edges."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from compare_drape_surfaces import read_surface
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save
from test_skirt_boundary_evidence import boundary_loops


def order_loop(segments):
    neighbors = defaultdict(list)
    for a,b in segments:
        a,b = tuple(a),tuple(b)
        neighbors[a].append(b)
        neighbors[b].append(a)
    start = min(neighbors)
    order = [start]
    end = min(neighbors[start])
    while end!=start:
        a,b = neighbors[end]
        previous = order[-1]
        order.append(end)
        end = a if b==previous else b
    if len(order)!=len(neighbors):
        raise ValueError("Boundary component is not one cycle")
    return np.array(order)


def lower_bounds(mesh):
    loops = boundary_loops(mesh,with_geometry=True)
    if not loops or not loops[0]["simple"]:
        return {}
    v = order_loop(loops[0]["segments"])
    hull = ConvexHull(v[:,[0,2]])
    result = {"planar_area":float(np.sqrt(4*np.pi*hull.volume)), "planar_hull":float(hull.area),
              "full_curve":loops[0]["length_mm"]}
    for count in (8,32):
        if len(v)>=count:
            pts=v[np.arange(count)*len(v)//count]
            total=np.linalg.norm(pts-np.roll(pts,1,axis=0),axis=1).sum()
            # Each endpoint may be mislocalized by up to 1 mm in Euclidean distance.
            result[f"chords{count}"]=float(max(0,total-2*count))
    return result


def run(targets, previous, out):
    registration=read(targets/"protocol.json")
    save(out/"protocol.json",{"targets":digest(targets/"protocol.json"),"source":digest(Path(__file__)),
         "primary":"eight ordered hem vertices, worst-case 1mm point error; assume 5% allowable total edge stretch",
         "comparators":"top-projected hull area and perimeter, 32 ordered points, full 3D hem; vary strain assumption"})
    summary={}
    for gid in registration["ids"]:
        sid=gid.split("__")[-1]
        trace=read(targets/sid/"trace.json")
        hems=trace["candidate_hems_mm"]
        if hems["keep"]<=hems["undo"]:
            raise ValueError("Expected gathered candidate to have the longer material edge")
        rows=[]
        for obs in trace["observations"]:
            truth=obs["truth"]
            rel=Path(sid)/truth/str(obs["repeat"])/"result.json"
            result=read(next(base/rel for base in (targets,*previous) if (base/rel).is_file()))
            if result["stamp"]["source"]!=digest(targets/sid/truth/(sid+"_specification.json")):
                raise ValueError("Target simulation belongs to another cut")
            bounds={}
            if not result.get("failure"):
                mesh=Path(result["drape"]["final_mesh"])
                bounds=lower_bounds(read_surface(mesh,10))
                if bounds and abs(bounds["full_curve"]-obs["hem_mm"])>1e-5:
                    raise ValueError("Different target boundary loop")
            rows.append({"truth":truth,"repeat":obs["repeat"],"lower_mm":bounds})
            for feature in ("planar_area","planar_hull","chords8","chords32","full_curve"):
                for stretch in (0,5,10):
                    s=summary.setdefault(f"{feature}/{stretch}",dict(n=0,correct=0,false_keep=0,incompatible=0,
                                                                    true_stretch_exceeded=0,missing=0))
                    s["n"]+=1
                    if feature not in bounds:
                        s["missing"]+=1
                        continue
                    bound=bounds[feature]
                    scale=1+stretch/100
                    if bound>hems["keep"]*scale:
                        s["incompatible"]+=1
                    elif bound>hems["undo"]*scale:
                        s["correct" if truth=="keep" else "false_keep"]+=1
                    s["true_stretch_exceeded"]+=int(bounds["full_curve"]>hems[truth]*scale)
        save(out/(sid+".json"),{"id":gid,"hems_mm":hems,"observations":rows})
    save(out/"summary.json",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--targets",type=Path,required=True)
    p.add_argument("--previous",type=Path,nargs="*",default=[])
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.targets,a.previous,a.out)
