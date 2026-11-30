"""Compare the cross-face distance and dihedral energies in an isometric two-triangle fold."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from resolve_sleeve_from_drape import save
from sewable.pipeline.mesh import GarmentMesh
from sewable.pipeline.xpbd import XPBDConfig, build_constraints
from test_sewn_skirt_area import MEASUREMENTS


def fold(h, bending, angle):
    xy=h*np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    x=np.column_stack([xy,np.zeros(4)])
    mesh=GarmentMesh(["square"],xy,np.zeros(4,int),np.array([[0,1,2],[0,2,3]]),np.zeros(2,int),{},{},[],[],h,x)
    cfg=XPBDConfig(bend_compliance=1/(bending*9.80665e-5))
    c=build_constraints(mesh,cfg)
    axis=x[2]/np.linalg.norm(x[2])
    folded=x.copy()
    theta=np.deg2rad(angle)
    folded[3]=Rotation.from_rotvec(theta*axis).apply(x[3])
    def lengths(points,indices):
        return np.linalg.norm(points[indices[:,0]]-points[indices[:,1]],axis=1)
    stretch=float(np.max(abs(lengths(folded,c.stretch_idx)-lengths(x,c.stretch_idx))))
    if stretch>1e-9:
        raise ValueError("Fold changed an intrinsic edge length")
    extension=(lengths(folded,c.shear_idx)-lengths(x,c.shear_idx))[0]/1000
    link=extension**2/(2*c.shear_alpha[0])
    hinge=theta**2/(2*c.bend_alpha[0])
    return {"edge_error_mm":stretch,"distance_link_j":float(link),"dihedral_j":float(hinge),"energy_ratio":float(link/hinge)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    save(a.out,{name:{str(h):fold(h,bending,90) for h in (25.,12.5)} for name,_,bending,_ in MEASUREMENTS})
