"""Compare repair records on the same complete top and separate armhole motion from cuff drop."""
from itertools import combinations, permutations, product
from pathlib import Path
import argparse
import csv
import json
import sys

import numpy as np


def cuff_error_radius(query, target, alternative):
    """Largest uniform independent height error preserving the strict nearest target."""
    separation = alternative - target
    margin = np.sign(separation) * ((target + alternative) / 2 - query)
    if margin <= 0:
        return 0.
    return float(min(abs(separation) / 2, margin / 2))


def summary(parent):
    for body,mode,closed in product(["0.96-narrowArm","1.04-deepChest"],["fixed","free"],[False,True]):
        folder=parent/body/(mode+("-closed" if closed else ""))
        r=json.loads((folder/"scored.json").read_text())
        pairs=r["native_cross_seed"];queries=r["queries"];quality=r["quality"].values()
        out={"body":body,"armhole":mode,"closed":int(closed),"min_height":min(v["cuff"] for v in pairs),
             "max_height":max(v["cuff"] for v in pairs),"repeat":max(r["native_within_seed_pairs_mm"]),
             "mean_cap":np.mean([v["cap"] for v in pairs]),"mean_relative":np.mean([v["relative"] for v in pairs]),
             "height_pass":int(r["passes_registered_height"]),"settled":sum(v["settled"] for v in quality),
             "edge_clean":sum(not v["crossings"] for v in quality),"max_gap":max(v["gap"] for v in quality)}
        for k in ["height","surface"]:
            for m in ["correct","common","swapped"]:
                out[m+"_"+k+"_error"]=np.mean([q[m][k] for q in queries])
            for m in ["correct","common"]:
                out[m+"_"+k+"_hits"]=sum(q[m][k+"_hit"] for q in queries)
        out.update(face_clean_settled=None,valid_comparisons=None)
        if closed:
            audit=json.loads((folder/"contact_audit.json").read_text())
            assert not audit["initial"]["pairs"]
            good={k for k,v in audit["results"].items() if v["pairs"]==0 and v["settled"]}
            out["face_clean_settled"]=len(good)
            out["valid_comparisons"]=sum({f"decoded{q['intent']}-{q['decoder_seed']}",
                                          f"targetA-{q['reference_seed']}",f"targetB-{q['reference_seed']}"}<=good
                                         for q in queries)
        yield out


def condition(root, late=False):
    meta=json.loads((root/"protocol.json").read_text())
    fine=meta["fine"]
    ns=(32*fine+1)*(24*fine+1)
    names=["source","targetA","targetB","decodedA","decodedB","geometryOnly"]
    seeds=[101,211,307]
    values={}
    quality={}
    for n,s in product(names,seeds):
        with np.load(root/f"{n}-{s}.npz") as x:
            sleeve=x["late_xyz" if late else "xyz"][-2*ns:].reshape(2,24*fine+1,32*fine+1,3)[:,:,:-1]
            cuff = x["late_cuff" if late else "cuff"]
            np.testing.assert_allclose(cuff,sleeve[:,-1].mean(axis=1))
            values[n,s]={"height":cuff[:,1].mean(),"cap":sleeve[:,0,:,1].mean(),
                         "side":cuff[:,1],"surface":sleeve}
            quality[n+"-"+str(s)]={"settled":bool(x["settled"]),"frames":int(x["frames"]),
                                  "crossings":int(x["crossings"]),"gap":float(max(x["gaps"]))}
    paired=[]
    for i,j in permutations(seeds,2):
        a,b=values["targetA",i],values["targetB",j]
        gap=a["height"]-b["height"]
        cap=a["cap"]-b["cap"]
        paired.append({"A_seed":i,"B_seed":j,"cuff":gap,"cap":cap,"relative":gap-cap,"sides":(a["side"]-b["side"]).tolist()})
    within=[abs(values[n,i]["height"]-values[n,j]["height"]) for n in ["targetA","targetB"] for i,j in combinations(seeds,2)]
    rows=[]
    for tag in "AB":
        other="B" if tag=="A" else "A"
        for i,j in permutations(seeds,2):
            target=values["target"+tag,j]
            row={"intent":tag,"decoder_seed":i,"reference_seed":j}
            for method,n in [("correct","decoded"+tag),("swapped","decoded"+other),("common","geometryOnly"),("original","source")]:
                v=values[n,i]
                row[method]={"height":abs(v["height"]-target["height"]),
                             "surface":np.linalg.norm(v["surface"]-target["surface"],axis=-1).mean()}
            # Which native target is closer to the prediction? The paired common prediction is identical for A and B.
            for method,n in [("correct","decoded"+tag),("common","geometryOnly")]:
                v=values[n,i];alt=values["target"+other,j]
                row[method]["height_hit"]=bool(row[method]["height"]<abs(v["height"]-alt["height"]))
                row[method]["surface_hit"]=bool(row[method]["surface"]<np.linalg.norm(v["surface"]-alt["surface"],axis=-1).mean())
                if "contact" in meta:
                    row[method]["cuff_radius_mm"] = cuff_error_radius(v["height"],target["height"],alt["height"])
            rows.append(row)
    result = {"protocol":meta,"native_cross_seed":paired,"native_within_seed_pairs_mm":within,
            "passes_registered_height":bool(max(r["cuff"] for r in paired)<-max(within)),
            "queries":rows,"quality":quality}
    if "contact" in meta:
        valid = set()
        for s in seeds:
            starts = set()
            for name in names:
                with np.load(root/f"{name}-{s}.npz") as x:
                    starts.add(str(x["start"]))
                    audit = json.loads(str(x["row"]))
                if audit["outcome"] == "static" and audit["final_pairs"] == 0 and audit["max_seam_mm"] < .001:
                    valid.add((name,s))
            if len(starts) != 1:
                raise ValueError(f"unmatched input pose at seed {s}")
        for q in rows:
            i,j = q["decoder_seed"],q["reference_seed"]
            q["all_valid"] = ({(k,i) for k in ("decodedA","decodedB","geometryOnly","source")}
                              | {(k,j) for k in ("targetA","targetB")}) <= valid
        result["valid_assemblies"] = len(valid)
        result["comparable_queries"] = sum(q["all_valid"] for q in rows)
        if all((n,i) in valid for n in ("targetA","targetB") for i in seeds):
            sides = np.asarray([r["sides"] for r in paired])
            repeats = np.asarray([np.abs(values[n,i]["side"] - values[n,j]["side"])
                                  for n in ("targetA","targetB") for i,j in combinations(seeds,2)])
            result["separate_wrists"] = {"min_A_minus_B":sides.min(axis=0).tolist(),
                                         "max_A_minus_B":sides.max(axis=0).tolist(),
                                         "max_repeat":repeats.max(axis=0).tolist(),
                                         "passes":(sides.max(axis=0) < -repeats.max(axis=0)).tolist()}
        if not late:
            result["extended_endpoint"] = condition(root, late=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--summary",action="store_true")
    a=p.parse_args()
    if a.summary:
        rows=list(summary(a.directory))
        w=csv.DictWriter(sys.stdout,fieldnames=rows[0],lineterminator="\n")
        w.writeheader();w.writerows(rows)
        sys.exit()
    result=condition(a.directory)
    (a.directory/"scored.json").write_text(json.dumps(result,indent=2))
    r=result["native_cross_seed"];q=result["queries"];quality=result["quality"].values()
    print("native cuff range",*[round(v,2) for v in [min(x["cuff"] for x in r),max(x["cuff"] for x in r)]],
          "repeat",round(max(result["native_within_seed_pairs_mm"]),2),"pass",result["passes_registered_height"])
    print("mean cap and relative",*[round(np.mean([x[k] for x in r]),2) for k in ["cap","relative"]])
    print("clean/settled/maxGap",sum(not v["crossings"] for v in quality),sum(v["settled"] for v in quality),
          round(max(v["gap"] for v in quality),2))
    for k in ["height","surface"]:
        print(k,"correct/common/swapped errors",*[round(np.mean([x[m][k] for x in q]),2) for m in ["correct","common","swapped"]],
              "hits correct/common",*[sum(x[m][k+"_hit"] for x in q) for m in ["correct","common"]])
