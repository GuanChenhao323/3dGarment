"""Summarize valid matched whole-garment retrievals without treating seeds as new designs."""
import argparse
import csv
from itertools import permutations
import json
from pathlib import Path
import sys

import numpy as np

from score_diana_bodice import condition, cuff_error_radius


def mean_or_blank(values):
    return float(np.mean(values)) if values else None


def trace(root):
    fixture = json.loads((root/"input.json").read_text())
    data = fixture["designs"]
    scored = condition(root/"free-ccd-local")
    for t,setting in zip("AB",fixture["settings"]):
        target = data["target"+t]
        queries = [q for q in scored["queries"] if q["intent"]==t and q["all_valid"]]
        for method,name in (("correct","decoded"+t),("common","geometryOnly"),
                            ("swapped","decoded"+("B" if t=="A" else "A"))):
            candidate = data[name]
            diff = np.asarray(candidate["points"]) - np.asarray(target["points"])
            yield dict(body=root.name,history=t,source_ease_percent=setting/10,
                       requested_change_pp=fixture["edit"]/10,method=method,
                       identical_cut=int(candidate["cut"]==target["cut"]),
                       max_outline_mm=float(np.linalg.norm(diff,axis=1).max()),
                       valid_queries=len(queries),total_queries=6,
                       cuff_mae_mm=mean_or_blank([q[method]["height"] for q in queries]),
                       sleeve_mae_mm=mean_or_blank([q[method]["surface"] for q in queries]))


def summarize(root):
    scored = condition(root/"free-ccd-local")
    quality = {}
    for path in (root/"free-ccd-metric").glob("*.json"):
        r = json.loads(path.read_text())
        if "last" in r:
            quality[r["design"],r["seed"]] = r
    for epoch in ("registered","one_second","metric_relaxed"):
        s = scored["extended_endpoint"] if epoch == "one_second" else scored
        for m in ("correct","common","swapped","original"):
            height,surface,hits,radii,query_radii = [],[],[],[],[]
            for q in s["queries"]:
                if not q["all_valid"]:
                    continue
                which = q["intent"]
                other = "B" if which == "A" else "A"
                n = {"correct":"decoded"+which,"common":"geometryOnly","swapped":"decoded"+other,"original":"source"}[m]
                i,j = q["decoder_seed"],q["reference_seed"]
                if epoch == "metric_relaxed":
                    keys = [(n,i),("target"+which,j),("target"+other,j)]
                    if not all(k in quality for k in keys):
                        raise RuntimeError("geometrically valid result is missing its metric relaxation")
                    y,t,a = [quality[k]["last"]["cuff_height_mm"] for k in keys]
                else:
                    key = "cuff" if epoch == "registered" else "late_cuff"
                    vals = []
                    for name,seed in ((n,i),("target"+which,j),("target"+other,j)):
                        with np.load(root/"free-ccd-local"/f"{name}-{seed}.npz") as data:
                            vals.append(float(data[key][:,1].mean()))
                    y,t,a = vals
                    surface.append(q[m]["surface"])
                height.append(abs(y-t))
                hits.append(abs(y-t)<abs(y-a))
                radii.append(cuff_error_radius(y,t,a))
                query_radii.append(max(0.,np.sign(a-t)*((a+t)/2-y)))
            gaps = [k["cuff"] for k in s["native_cross_seed"]]
            within = s["native_within_seed_pairs_mm"]
            if epoch == "metric_relaxed":
                targets = {(k,i):v["last"]["cuff_height_mm"] for (k,i),v in quality.items() if k.startswith("target")}
                # A failure removes the corresponding separation criterion for this body.
                if len(targets)==6:
                    pairs = list(permutations((101,211,307),2))
                    gaps = [targets["targetA",i]-targets["targetB",j] for i,j in pairs]
                    within = [abs(targets[n,i]-targets[n,j]) for n in ("targetA","targetB") for i,j in pairs]
                else:
                    gaps,within = [],[]
            rv = np.asarray(radii)
            yield dict(body=root.name,endpoint=epoch,method=m,valid_assemblies=s["valid_assemblies"],
                       queries_total=len(s["queries"]),queries_valid=len(hits),height_hits=int(sum(hits)),
                       guaranteed_half_mm=int(sum(rv>.5)),guaranteed_one_mm=int(sum(rv>1.)),
                       guaranteed_two_mm=int(sum(rv>2.)),height_mae_mm=mean_or_blank(height),
                       fixed_refs_half_mm=int(sum(np.asarray(query_radii)>.5)),
                       fixed_refs_one_mm=int(sum(np.asarray(query_radii)>1.)),
                       sleeve_mae_mm=mean_or_blank(surface),a_minus_b_min_mm=min(gaps,default=None),
                       a_minus_b_max_mm=max(gaps,default=None),max_repeat_mm=max(within,default=None))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--trace",action="store_true")
    args = p.parse_args()
    collect = trace if args.trace else summarize
    rows = [r for b in ("0.96-narrowArm","1.04-deepChest") for r in collect(args.root/b)]
    writer = csv.DictWriter(sys.stdout,fieldnames=rows[0],lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
