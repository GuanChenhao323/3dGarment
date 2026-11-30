"""Compare both solver repeats in both surface-distance directions for an edited sleeve."""

import argparse
import hashlib
from pathlib import Path

from scipy.spatial import cKDTree
from compare_drape_surfaces import read_surface, sample_points
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save
from score_cap_local_surfaces import cap_sites
from test_visible_cap_scan import distances


def score(study, task, candidates=("previous","connected")):
    proto = read(study/"protocol.json")
    gid = proto["id"]
    sid = gid.split("__")[-1]
    meshes, points, masks, hashes = {}, {}, {}, {}
    arms = ("target", *candidates)
    for arm in arms:
        folder = study/task/arm
        spec = folder/(sid+"_specification.json")
        for j in range(2):
            key = arm+str(j)
            record = read(folder/str(j)/"result.json")
            if record["protocol"]["pattern"] != digest(spec) or record["protocol"]["repeat"] != j:
                raise ValueError("Simulation specification or repeat mismatch")
            if record.get("failure"):
                return {"id":gid,"unavailable":key,"failure":record["failure"]}
            path = Path(record["drape"]["final_mesh"])
            hashes[key] = digest(path)
            meshes[key] = read_surface(path,10)
            # Use identical triangle-sampling variates for all three arms of each repeat.
            seed = int.from_bytes(hashlib.sha256(f"{gid}/{task}/{j}".encode()).digest()[:4],"big")
            points[key] = sample_points(meshes[key],2000,seed)
            sites,_ = cap_sites(path,sid,spec)
            masks[key] = cKDTree(sites).query(points[key])[0]<=50.
    if len(set(hashes.values()))!=2*len(arms) or not all(v.any() for v in masks.values()):
        return {"id":gid,"unavailable":"duplicate mesh or empty sleeve support","hashes":hashes}

    def directed(source, destination):
        ds = distances(points[source],meshes[destination])
        return float(ds[masks[source]].mean()),float(ds.mean())

    rows = {}
    for j in range(2):
        target = "target"+str(j)
        for i in range(2):
            row = rows[f"{j}/{i}"] = {}
            for arm in candidates:
                candidate = arm+str(i)
                f,g = directed(target,candidate)
                r,h = directed(candidate,target)
                row[arm] = dict(target_to_cut_local_mm=f,cut_to_target_local_mm=r,
                                symmetric_local_mm=(f+r)/2,symmetric_global_mm=(g+h)/2)
    noise = {arm:sum(directed(arm+str(i),arm+str(1-i))[0] for i in range(2))/2
             for arm in arms}
    return {"id":gid,"hashes":hashes,"rows":rows,"opposite_repeat_symmetric_local_mm":noise}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--task",choices=("repair","edit"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--only",choices=("previous","connected"),
                        help="Measure one available arm against the native target independently.")
    args = parser.parse_args()
    save(args.out,dict(score(args.study,args.task,(args.only,) if args.only else ("previous","connected")),scorer=digest(Path(__file__)),
                       protocol=digest(args.study/"protocol.json"),task=args.task))
