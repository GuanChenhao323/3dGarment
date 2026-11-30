"""Summarize matched-placement Diana height and surface tests from the archived meshes."""

import argparse
import csv
from itertools import combinations, permutations, product
import json
from pathlib import Path
import sys

import numpy as np


def summarize(root):
    source=json.loads((root/"fixture-input.json").read_text())
    seeds=[101,211,307]
    for iterations in [1,4]:
        suffix="" if iterations==1 else "4"
        audit=json.loads((root/f"mesh-audit-coarse{suffix}-common-fine{suffix}-common.json").read_text())
        for fine,folder in enumerate(["coarse","fine"],1):
            name=f"{folder}{suffix}-common"
            metadata=json.loads((root/name/"scores.json").read_text())
            heights={}
            for n,s in product(source["designs"],seeds):
                with np.load(root/name/f"{n}-{s}.npz") as x:
                    assert bool(x["common_placement"])
                    heights[n,s]=float(x["xyz"][-1,:-1,1].mean())
            gaps=[heights["targetA",s]-heights["targetB",t] for s,t in permutations(seeds,2)]
            repeats=[abs(heights[n,s]-heights[n,t]) for n in ["targetA","targetB"] for s,t in combinations(seeds,2)]
            retrieval=metadata["retrieval"]
            cuff_hits=0
            for row in retrieval:
                q=heights["decoded"+row["tag"],row["query_seed"]]
                t=row["ref_seed"]
                correct=heights["target"+row["tag"],t]
                wrong=heights["target"+("B" if row["tag"]=="A" else "A"),t]
                cuff_hits+=int(abs(q-correct)<abs(q-wrong))
            yield {"body":source["shape"],"fine":fine,"iterations":iterations,
                   "min_gap":min(gaps),"mean_gap":np.mean(gaps),"max_gap":max(gaps),
                   "max_repeat":max(repeats),"height_hits":cuff_hits,
                   "surface_hits":sum(x["correct_mm"]<x["swapped_mm"] for x in retrieval),
                   "clean":sum(v["intersecting_edges"]==0 for v in audit["grids"][name]["quality"].values()),
                   "settled":sum(v["settled"] for v in metadata["quality"].values())}


def plot(rows,path):
    import matplotlib
    matplotlib.use("pdf")
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(1,2,figsize=(6.6,2.55),sharex=True,sharey=True)
    for ax,body,title in zip(axes,["narrowArm","deepChest"],["Narrow arm","Deep chest"],strict=True):
        r=[v for v in rows if v["body"]==body]
        assert [(int(v["iterations"]),int(v["fine"])) for v in r]==[(1,1),(1,2),(4,1),(4,2)]
        for i,v in enumerate(r):
            lo,mid,hi=(float(v[k]) for k in ["min_gap","mean_gap","max_gap"])
            repeat=float(v["max_repeat"])
            ax.plot([-repeat,repeat],[i,i],color="#999999",lw=4,solid_capstyle="butt",label="Same target" if not i else None)
            ax.plot([lo,hi],[i,i],color="#14615c",lw=2,label="Target A minus B" if not i else None)
            ax.plot(mid,i,"o",color="#14615c",ms=4)
        ax.axvline(0,color="#333333",lw=.65)
        ax.set_title(title,fontsize=10)
        ax.tick_params(labelsize=8)
        ax.spines[["right","top","left"]].set_visible(False)
        ax.grid(axis="x",color="#dedede",lw=.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(4),["Coarse · 1","Fine · 1","Coarse · 4","Fine · 4"])
    axes[0].invert_yaxis()
    fig.supxlabel("Vertical cuff-center difference (mm)",fontsize=9,y=.14)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False,fontsize=8)
    fig.subplots_adjust(left=.16,right=.99,bottom=.34,top=.84,wspace=.12)
    fig.savefig(path,bbox_inches="tight",pad_inches=.04)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots",type=Path,nargs="*")
    p.add_argument("--plot",type=Path)
    p.add_argument("--csv",type=Path)
    a=p.parse_args()
    if a.plot:
        with a.csv.open(newline="") as f:
            plot(list(csv.DictReader(f)),a.plot)
    else:
        rows=[row for root in a.roots for row in summarize(root)]
        w=csv.DictWriter(sys.stdout,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
