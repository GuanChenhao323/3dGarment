"""Opt-in local geometry inequalities and conservative candidate-step protection.

Length rows are mm; angle rows use 1mm/radian; area rows use 1mm/400mm2.
Geometry rows are solver-internal and never inserted into the user's graph.
"""
import math
import numpy as np
from .constraints import Row,edge_length,_deriv_jac,_add
from ..check.t1_cut import vertex_angle,check_t1
from ..check.config import CheckConfig
from ..check.report import Report
from ..compile.geom import signed_area

def failures(pattern):
    # Same T1 failure predicates/thresholds; omit warning-only feature-width work.
    from ..core.geometry import decimate_min_spacing
    from ..compile.geom import self_intersections
    cfg=CheckConfig();out=set()
    for name,pan in pattern.panels.items():
        def add(check,edge=None,vertex=None):out.add((check,name,edge,vertex))
        worst=0.
        for i,(e,(a,b)) in enumerate(zip(pan.edges,pan.endpoints)):
            worst=max(worst,float(np.linalg.norm(e.start-pan.vertices[a])),float(np.linalg.norm(e.end-pan.vertices[b])))
            if e.length()<cfg.min_edge_len_mm:add('degenerate_edge',edge=i)
        if worst>cfg.closure_tol_mm:add('closure')
        try:outline=pan.outline(cfg.flatten_tol_mm)
        except Exception:add('flatten_error');continue
        extent=float((outline.max(axis=0)-outline.min(axis=0)).max())
        if extent<cfg.min_extent_mm or extent>cfg.max_extent_mm:add('unit_extent')
        area=signed_area(outline)
        if abs(area)<cfg.min_panel_area_mm2:add('tiny_panel')
        if area<0:add('orientation_cw')
        dec=decimate_min_spacing(np.vstack([outline,outline[:1]]),1.)[:-1]
        if self_intersections(dec,True):add('self_intersection')
        for k,e in enumerate(pan.edges):
            if vertex_angle(pan.edges[k-1],e)<cfg.spike_angle_deg:add('spike',vertex=int(pan.endpoints[k][0]))
    return out

def geometry_rows(prob):
    rows=[];idx=prob.vidx
    for name,pan in prob.pattern.panels.items():
        for ei,e in enumerate(pan.edges):
            length,grads=edge_length(prob.pattern,idx,(name,ei))
            v=1.01-length if length<1. else 0.
            rows.append(Row('@geometry',f'edge:{name}:{ei}','ineq',v,{s:-g for s,g in grads.items()} if v else {}))
            prev=(ei-1)%len(pan.edges);ein=pan.edges[prev];angle=vertex_angle(ein,e)
            v=math.radians(20.1-angle) if angle<20. else 0.;ag={}
            if v:
                for edge,t,sign,edge_i in [(ein,1.,-1.,prev),(e,0.,1.,ei)]:
                    d=np.asarray(edge.deriv(t),float).reshape(2);den=float(d@d)
                    if den<=1e-20:continue
                    angle_grad=np.array([-d[1],d[0]])/den
                    for slot,jac in zip(idx.edge_slots(name,edge_i),_deriv_jac(edge,t)):_add(ag,slot,sign*(jac.T@angle_grad))
            rows.append(Row('@geometry',f'angle:{name}:{ei}','ineq',v,ag))
        area=signed_area(pan.outline(.1));v=(401.-area)/400. if area<400. else 0.;grads={}
        if v:
            # Differentiate the same flattened signed-area quantity used by T1.
            for slot,key in enumerate(idx.slots):
                if key[0]!=name:continue
                gradient=np.zeros(2)
                for axis in (0,1):
                    vals=[]
                    for sign in (-1.,1.):
                        q=pan.copy();h=1e-4
                        if key[1]=='v':q.vertices[key[2],axis]+=sign*h;q.sync_edges()
                        else:q.edges[key[2]].pts[key[3]][axis]+=sign*h
                        vals.append(signed_area(q.outline(.1)))
                    gradient[axis]=-(vals[1]-vals[0])/(2e-4*400.)
                grads[slot]=gradient
        rows.append(Row('@geometry',f'area:{name}','ineq',v,grads))
    return rows

def guard_candidate(prob,old_failures):
    if prob.cfg.move_budget=='fail' and prob.displacement().max(initial=0.)>prob.cfg.max_move_mm+1e-9:
        return False,'move_budget'
    new=failures(prob.pattern)
    if new-old_failures:return False,'new_T1_failure'
    return True,''
