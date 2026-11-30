"""Compare the cuff measurements of native, decoded and common edits in valid full assemblies."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


CONDITIONS = ("targetA","decodedA","geometryOnly","decodedB","targetB")
BODIES = ("0.96-narrowArm","1.04-deepChest")
SEEDS = (101,211,307)


def records(root):
    for body in BODIES:
        for name in CONDITIONS:
            for seed in SEEDS:
                with np.load(root/body/"free-ccd-local"/f"{name}-{seed}.npz") as z:
                    status = json.loads(str(z["row"]))
                    yield dict(body=body,design=name,seed=seed,valid=int(status["outcome"]=="static" and
                               status["final_pairs"]==0 and status["max_seam_mm"] < .001),
                               height_mm=float(z["cuff"][:,1].mean()),late_mm=float(z["late_cuff"][:,1].mean()))


def plot(rows, dst):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1,2,sharex=True,sharey=True,figsize=(3.5,1.95))
    colors = ("#27536d","#27536d","#656565","#a14f2c","#a14f2c")
    for ax,b,title in zip(axes,BODIES,("Narrow arm","Deep chest")):
        sub = [r for r in rows if r["body"]==b and int(r["valid"])]
        native = [float(r["height_mm"]) for r in sub if r["design"].startswith("target")]
        center = np.mean(native)
        for j,n in enumerate(CONDITIONS):
            selected = [r for r in sub if r["design"]==n]
            for r in selected:
                k = SEEDS.index(int(r["seed"]))
                y = 4-j+(k-1)*.16
                height,late = [float(r[key])-center for key in ("height_mm","late_mm")]
                ax.plot([height,late],[y,y],color=colors[j],lw=.9)
                ax.plot(late,y,"|",color=colors[j],ms=6)
                ax.scatter(height,y,s=10,marker=("o","s","^")[k],color=colors[j],zorder=3)
        ax.axvline(0,color="#a8afb3",lw=.7,zorder=0)
        ax.grid(axis="x",color="#e3e7e9",lw=.6)
        ax.set_title(title,fontsize=8)
        ax.set_yticks(range(5),("Native B","Decoded B","Common edit","Decoded A","Native A"),fontsize=8)
        ax.set_ylim(-.5,4.5)
        ax.spines[["right","top","left"]].set_visible(False)
        ax.tick_params(axis="x",length=2,labelsize=7)
        ax.tick_params(axis="y",length=0,labelsize=7)
    fig.supxlabel("Mean cuff height relative to native targets (mm)",fontsize=7)
    fig.subplots_adjust(left=.23,right=.98,bottom=.24,top=.87,wspace=.18)
    fig.savefig(dst,bbox_inches="tight",pad_inches=.04)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export",type=Path)
    mode.add_argument("--csv",type=Path)
    p.add_argument("--plot",type=Path)
    args = p.parse_args()
    if args.export:
        rows = list(records(args.export))
        w = csv.DictWriter(sys.stdout,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    else:
        if args.plot is None:
            p.error("--csv requires --plot")
        with args.csv.open(newline="") as f:
            plot(list(csv.DictReader(f)),args.plot)
