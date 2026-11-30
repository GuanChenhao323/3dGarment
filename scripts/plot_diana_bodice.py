"""Render the first registered native target with the same orthographic camera in all views."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np

from drape_diana_bodice import assemble


def render(root,dst):
    data=json.loads((root/"input.json").read_text())
    factory,_,caps,wrists=assemble(data,1)
    mesh=factory("targetA")
    states=[("Initial placement",mesh.x)]
    for key,title in [("fixed-closed","Fixed armholes"),("free-closed","Free armholes")]:
        with np.load(root/key/"targetA-101.npz") as result:
            states.append((title,result["xyz"]))
    colors=np.array([[.53,.73,.74],[.40,.57,.62],[.83,.57,.35],[.83,.57,.35]])
    yaw=np.deg2rad(15)
    view=np.array([[np.cos(yaw),0,-np.sin(yaw)],[0,1,0],[np.sin(yaw),0,np.cos(yaw)]])
    fig,axes=plt.subplots(1,3,figsize=(7.4,3.35),sharex=True,sharey=True)
    low,high=np.full(2,np.inf),np.full(2,-np.inf)
    for ax,(title,x) in zip(axes,states,strict=True):
        xyz=x@view.T
        triangles=xyz[mesh.faces]
        ordering=np.argsort(triangles[:,:,2].mean(axis=1),kind="stable")
        edges=np.diff(triangles,axis=1)
        normal=np.cross(edges[:,0],edges[:,1])
        normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
        shade=.55+.45*abs(normal@np.array([-.4,.2,.8944]))
        rgb=colors[mesh.face_panel]*shade[:,None]
        ax.add_collection(PolyCollection(triangles[ordering,:,:2],facecolors=rgb[ordering],
                                         edgecolors=rgb[ordering],linewidth=.22))
        centers=xyz[wrists].mean(axis=1)
        ax.scatter(*centers[:,:2].T,s=8,c="#292522",zorder=4)
        low=np.minimum(low,xyz[:,:2].min(axis=0));high=np.maximum(high,xyz[:,:2].max(axis=0))
        ax.set_aspect("equal");ax.set_title(title,fontsize=9);ax.axis("off")
    for ax in axes:
        ax.set_xlim(low[0]-8,high[0]+8);ax.set_ylim(low[1]-34,high[1]+12)
    axes[0].plot([low[0]+8,low[0]+108],[low[1]-18]*2,color="#302d2b",lw=1.3)
    axes[0].text(low[0]+120,low[1]-18,"100 mm",fontsize=6,va="center")
    fig.subplots_adjust(wspace=.02,left=.01,right=.99,top=.91,bottom=.02)
    fig.savefig(dst,dpi=200,bbox_inches="tight",pad_inches=.03)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("body_root",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    render(a.body_root,a.output)
