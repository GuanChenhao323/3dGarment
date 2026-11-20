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
    rep=Report(pattern.name);check_t1(pattern,rep,CheckConfig())
    return {(i.check,i.ids.get('panel'),i.ids.get('edge'),i.ids.get('vertex')) for i in rep.items if i.status=='fail'}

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
