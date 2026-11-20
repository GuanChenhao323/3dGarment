"""Opt-in bounded-error discretization. Does not alter source curves or design endpoints."""
from __future__ import annotations
import math
import numpy as np

class QualityConflict(ValueError):
    def __init__(self, code, **details):
        self.code, self.details = code, details
        super().__init__(f'{code}: {details}')

def rounding_bound(profile):
    return math.sqrt(2) * .5 * 10.**(-profile.decimals) / profile.unit_scale

def budget(profile):
    value = profile.chord_tol_mm - rounding_bound(profile) - 1e-8
    if value <= 0: raise QualityConflict('precision_conflict', tolerance=profile.chord_tol_mm)
    return value

def distances(points, a, b):
    d=b-a; den=float(d@d)
    if den < 1e-24:return np.linalg.norm(points-a,axis=1)
    t=np.clip((points-a)@d/den,0.,1.)
    return np.linalg.norm(points-a-t[:,None]*d,axis=1)

def _split(ctrl):
    rows=[ctrl]
    while len(rows[-1])>1:rows.append((rows[-1][:-1]+rows[-1][1:])*.5)
    return np.array([r[0] for r in rows]),np.array([r[-1] for r in rows[::-1]])

def flatten_bounded(edge, tol, max_depth=24, max_points=16384):
    if edge.kind=='line':return np.array([edge.start,edge.end])
    if edge.kind=='arc':
        _,radius,theta=edge._geom()
        da=2*math.acos(max(-1.,min(1.,1-tol/radius)))
        n=max(1,int(math.ceil(theta/max(da,1e-12))))
        if n+1>max_points:raise QualityConflict('point_limit',kind=edge.kind)
        points=np.array([edge.point(t) for t in np.linspace(0.,1.,n+1)])
        points[0],points[-1]=edge.start,edge.end
        return points
    if edge.kind not in ('quadratic','cubic'):raise QualityConflict('unsupported_curve',kind=edge.kind)
    out=[np.array(edge.start)];stack=[(np.array(edge.pts),0)]
    while stack:
        ctrl,depth=stack.pop()
        if float(distances(ctrl,ctrl[0],ctrl[-1]).max()) <= tol:
            out.append(ctrl[-1])
        else:
            if depth>=max_depth:raise QualityConflict('depth_limit',kind=edge.kind)
            left,right=_split(ctrl);stack.extend([(right,depth+1),(left,depth+1)])
        if len(out)+len(stack)>max_points:raise QualityConflict('point_limit',kind=edge.kind)
    return np.array(out)

def written(points, profile):
    return np.array([[float(f'{v*profile.unit_scale:.{profile.decimals}f}')/profile.unit_scale for v in p] for p in points])

def simplify_open(poly, tolerance, spacing=0., profile=None, max_candidates=2048):
    """Deterministic shortest path on ordered reference vertices; no skip of an anchor.

    Entire reference segments are within tolerance of each selected chord because
    distance to a convex segment is convex. The reference-to-curve budget is separate.
    Failure of this finite candidate search is not proof of geometric infeasibility.
    """
    poly=np.asarray(poly,float);n=len(poly)
    if n>max_candidates:raise QualityConflict('candidate_limit',n=n)
    quant=written(poly,profile) if profile else poly
    cost=[math.inf]*n;prev=[-1]*n;cost[0]=0
    for j in range(1,n):
        for i in range(j-1,-1,-1):
            if cost[i]+1>=cost[j]:continue
            if np.linalg.norm(poly[j]-poly[i]) < spacing-1e-9:continue
            if np.linalg.norm(quant[j]-quant[i]) < spacing-1e-9:continue
            if float(distances(poly[i:j+1],poly[i],poly[j]).max())>tolerance:continue
            cost[j]=cost[i]+1;prev[j]=i
    if prev[-1]<0:raise QualityConflict('spacing_conflict',endpoint_distance=float(np.linalg.norm(poly[-1]-poly[0])),n_candidates=n,spacing=spacing,detail='no certified path in finite candidate set')
    ids=[n-1]
    while ids[-1]:ids.append(prev[ids[-1]])
    ids.reverse();return np.array(ids,int)

def edge_polyline(edge, profile):
    total=budget(profile);dense=flatten_bounded(edge,total*.25)
    spacing=profile.cutter_spacing_mm if profile.quality_mode=='strict' else 0.
    ids=simplify_open(dense,total*.75,spacing,profile)
    return dense[ids]

def cut_polyline(poly,tags,profile):
    """Tag3 is a source design corner; tag1/2/4 are generated joins/curve/loop points."""
    from . import geom
    n=len(poly);anchors=np.flatnonzero(tags==3).tolist()
    if not anchors:anchors=[0]
    chosen=[]
    for k,a in enumerate(anchors):
        b=anchors[(k+1)%len(anchors)]
        seq=np.arange(a,b+1) if b>a else np.r_[np.arange(a,n),np.arange(0,b+1)]
        ids=simplify_open(poly[seq],budget(profile),profile.cutter_spacing_mm,profile)
        chosen.extend(seq[ids[:-1]].tolist())
    q=poly[chosen];t=tags[chosen]
    if len(q)<3 or geom.signed_area(q)<=0:raise QualityConflict('cut_geometry_conflict',detail='degenerate or reversed simplified cut')
    if geom.self_intersections(q) or geom.vertex_touches(q):raise QualityConflict('cut_geometry_conflict',detail='simplification introduced crossing or contact')
    quant=written(q,profile)
    if geom.self_intersections(quant) or geom.vertex_touches(quant) or geom.signed_area(quant)<=0:
        raise QualityConflict("cut_geometry_conflict", detail="output rounding invalidates simplified cut")
    return q,t
