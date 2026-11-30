"""Compare repair records on the same complete top and separate armhole motion from cuff drop."""
from itertools import combinations, permutations, product
from pathlib import Path
import argparse
import json

import numpy as np


def condition(root):
    meta=json.loads((root/"protocol.json").read_text())
    fine=meta["fine"]
    ns=(32*fine+1)*(24*fine+1)
    names=["source","targetA","targetB","decodedA","decodedB","geometryOnly"]
    seeds=[101,211,307]
    values={}
    quality={}
    for n,s in product(names,seeds):
        with np.load(root/f"{n}-{s}.npz") as x:
            sleeve=x["xyz"][-2*ns:].reshape(2,24*fine+1,32*fine+1,3)[:,:,:-1]
            np.testing.assert_allclose(x["cuff"],sleeve[:,-1].mean(axis=1))
            values[n,s]={"height":x["cuff"][:,1].mean(),"cap":x["cap"][:,1].mean(),
                         "side":x["cuff"][:,1],"surface":sleeve}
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
            rows.append(row)
    return {"protocol":meta,"native_cross_seed":paired,"native_within_seed_pairs_mm":within,
            "passes_registered_height":bool(max(r["cuff"] for r in paired)<-max(within)),
            "queries":rows,"quality":quality}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    a=p.parse_args()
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
