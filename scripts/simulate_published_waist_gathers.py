"""Simulate a dimension-matched approximation of the sewn skirts of Tsuji et al. (1981)."""

import argparse
from math import pi
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save
from sewable.eval.metrics import _scanline_mask
from sewable.pipeline.body import SDFGrid
from sewable.pipeline.mesh import GarmentMesh
from sewable.pipeline.xpbd import XPBDConfig, build_constraints, simulate
from test_sewn_skirt_area import MEASUREMENTS


class CircularStand:
    """Truncated stand, circular waist and hip sections, with dimensions in millimetres."""

    def sdf(self, x):
        y=x[:,1]
        radius=(620+(900-620)*np.clip(-y/190,0,1))/(2*pi)
        side=(np.hypot(x[:,0],x[:,2])-radius)/np.hypot(1,280/(190*2*pi))
        return np.maximum.reduce([side,y,-190-y])

    def ensure_grid(self):
        step=10.
        origin=np.array([-450.,-800.,-450.])
        xyz=np.stack(np.meshgrid(np.arange(-450,451,step),np.arange(-800,81,step),
                                 np.arange(-450,451,step),indexing="ij"),axis=-1)
        return SDFGrid(origin,step,self.sdf(xyz.reshape(-1,3)).reshape(xyz.shape[:3]))


def make_mesh(ratio, folds, spacing, init_depth=100.):
    panels=2 if ratio==2 else 3
    width=620.*ratio/panels
    nx=int(np.ceil(width/spacing))
    depths=np.unique(np.r_[0.,20.,np.arange(spacing,680,spacing),680.])
    grid=np.arange(len(depths)*(nx+1)).reshape(len(depths),nx+1)
    a,b=grid[:-1,:-1].ravel(),grid[:-1,1:].ravel()
    c,d=grid[1:,:-1].ravel(),grid[1:,1:].ravel()
    # Material x increases along the hem; material y increases towards the waist.
    faces=np.vstack([np.stack([a,c,d],axis=1),np.stack([a,d,b],axis=1)])
    mesh=GarmentMesh([f"panel{i}" for i in range(panels)],
        np.tile(np.stack(np.meshgrid(np.linspace(0,width,nx+1),-depths),axis=-1).reshape(-1,2),(panels,1)),
        np.repeat(np.arange(panels),grid.size),np.vstack([faces+i*grid.size for i in range(panels)]),
        np.repeat(np.arange(panels),len(faces)),{}, {},
        [np.column_stack([grid[:,-1]+i*grid.size,grid[:,0]+((i+1)%panels)*grid.size]) for i in range(panels)],
        [((f"panel{i}",1),(f"panel{(i+1)%panels}",3),False) for i in range(panels)],spacing)
    theta=np.linspace(0,2*pi,8193)
    initial=np.zeros((panels,len(depths),nx+1,3))
    fractions=np.arange(panels*nx+1)/(panels*nx)
    for j,depth in enumerate(depths):
        base=(620+280*min(1,depth/190))/(2*pi)+1.
        # Start outside the stand with equally distributed gathers. Invert arc length so
        # neighboring material vertices have equal horizontal spacing on the initial loop.
        def ring(amplitude):
            r=base+amplitude*(1-np.cos(folds*theta))
            xy=np.column_stack([r*np.cos(theta),r*np.sin(theta)])
            s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
            return xy,s
        circumference=620*(1+(ratio-1)*min(1.,depth/init_depth))
        amplitude=brentq(lambda amp:ring(amp)[1][-1]-circumference,0,200) if circumference>ring(0)[1][-1] else 0.
        xy,s=ring(amplitude)
        xpos,zpos=[np.interp(fractions*s[-1],s,coord) for coord in xy.T]
        for i in range(panels):
            idx=slice(i*nx,(i+1)*nx+1)
            initial[i,j]=np.column_stack([xpos[idx],np.full(nx+1,-depth),zpos[idx]])
    mesh.x=initial.reshape(-1,3)
    # The waistband takes up excess on the top seam. Relax only the horizontal
    # material metric in its first 20 mm, leaving the rest of each cut unchanged.
    for i,j in np.vstack([mesh.edges(),mesh.interior_edge_quads()[:,2:4]]):
        a,b=mesh.rest_2d[[i,j]]
        uptake=max(0.,1-abs((a[1]+b[1])/2)/20)
        if uptake:
            dx,dy=b-a
            mesh.elastic_lengths_mm[tuple(sorted((int(i),int(j))))]=float(np.hypot(dx*(1-uptake*(1-1/ratio)),dy))
    pinned=np.concatenate([grid[0]+i*grid.size for i in range(panels)]).tolist()
    hem=np.concatenate([grid[-1,:-1]+i*grid.size for i in range(panels)])
    return mesh,pinned,hem


def footprint(positions, hem):
    points=positions[np.r_[hem,hem[0]]]
    xy=points[:-1,[0,2]]
    def area(step):
        lo=xy.min(axis=0)-step
        nx,ny=np.ceil((xy.max(axis=0)+step-lo)/step).astype(int)
        return float(_scanline_mask(xy,*lo,step,nx,ny).sum()*step**2/100)
    return {"area_cm2":area(0.5),"coarser_area_cm2":area(1.0),
            "hem_mm":float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())}


def intersection_zones(mesh, positions, nodes):
    from igl.copyleft.cgal import remesh_self_intersections
    _,_,pairs,_,_=remesh_self_intersections(positions.astype(float),mesh.faces.astype(np.int64),detect_only=True)
    left,right=mesh.faces[pairs[:,0]],mesh.faces[pairs[:,1]]
    # Faces that meet topologically along a sewn interface share a logical node.
    adjacent=(nodes[left][:,:,None]==nodes[right][:,None,:]).any(axis=(1,2))
    pairs=pairs[~adjacent]
    depth=-mesh.rest_2d[mesh.faces[pairs],1].mean(axis=(1,2))
    return {"raw_pairs":len(adjacent),"nonadjacent_pairs":len(pairs),"waist_band_0_20":int(np.sum(depth<=20)),
            "upper_20_190":int(np.sum((depth>20)&(depth<=190))),"below_hip":int(np.sum(depth>190))}


def run(a):
    _,mass,bending,percent=next(x for x in MEASUREMENTS if x[0]==a.fabric)
    cfg=XPBDConfig(backend="warp",device="cpu",density_kg_m2=mass*.1,
                   bend_compliance=1/(bending*9.80665e-5),frame_cap=a.frames,time_cap_s=a.time_cap,
                   substeps=a.substeps,damping=4.,self_thickness_mm=1.,zero_gravity_frames=5,
                   gravity_ramp_frames=20,record_every=60)
    cfg.shear_compliance /= a.cross_hinge_stiffness_scale
    save(a.out/"protocol.json",{"source":digest(Path(__file__)),"fabric":a.fabric,"ratio":a.ratio,"folds":a.folds,
         "spacing_mm":a.spacing,"initial_transition_mm":a.init_depth,"config":cfg.to_dict(),
         "stand":"620mm waist, 900mm hip at 190mm below waist, ideal circular sections",
         "unmeasured":"actual mannequin surface, fold initialization, stretching/shear, friction, and seam-band material uptake"})
    mesh,pins,hem=make_mesh(a.ratio,a.folds,a.spacing,a.init_depth)
    initial=footprint(mesh.x,hem)
    result=simulate(mesh,CircularStand(),cfg,pinned=pins)
    final=footprint(result.final,hem)
    # The target measurement enters only after simulation.
    expected=(62.*a.ratio)**2/(4*pi)*percent[a.ratio-2]/100
    report={"source":"https://doi.org/10.11428/jhej1951.32.463","initial":initial,
         "final":final,"measured_cm2":expected,"relative_area_error":(final["area_cm2"]-expected)/expected,
         "relative_hem_change":final["hem_mm"]/(620*a.ratio)-1,"run":result.summary(),
         "last_moving_fraction":float(result.history["moving_fraction"][-1])}
    if a.geometry_audit:
        nodes=build_constraints(mesh,cfg,pins).node
        report["tria_initial"]=intersection_zones(mesh,mesh.x,nodes)
        report["tria_final"]=intersection_zones(mesh,result.final,nodes)
    save(a.out/"result.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fabric",choices=[x[0] for x in MEASUREMENTS],required=True)
    p.add_argument("--ratio",type=int,choices=(2,3,4),required=True)
    p.add_argument("--folds",type=int,default=12)
    p.add_argument("--spacing",type=float,default=25.)
    p.add_argument("--frames",type=int,default=360)
    p.add_argument("--substeps",type=int,default=10)
    p.add_argument("--init-depth",type=float,default=100.,help="Distance below waist where the initial contour reaches its full material length")
    p.add_argument("--cross-hinge-stiffness-scale",type=float,default=1.,help="Scale the cross-face distance spring for a numerical ablation")
    p.add_argument("--time-cap",type=float,default=240.)
    p.add_argument("--geometry-audit",action="store_true",help="Localize nonadjacent triangle intersections by distance from waist")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if min(args.cross_hinge_stiffness_scale,args.init_depth,args.spacing,args.substeps)<=0:
        p.error("Positive stiffness scale, transition depth, spacing and substeps are required")
    run(args)
