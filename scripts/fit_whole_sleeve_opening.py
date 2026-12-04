"""Redraft a connected sleeve opening, including pieces stitched across the shoulder."""

from collections import Counter

import numpy as np
from anchor_cap_repairs import cuff_depth


def segment_fraction_error(raw, caps):
    """Compare sleeve and bodice fractions of each subdivided opening, invariant to total fullness."""
    torso = {t[0] for s,t in caps}
    by_panel = {s[0]:[] for s,t in caps}
    for seam in raw.stitches:
        for s,t in ((seam.a,seam.b),(seam.b,seam.a)):
            if s[0] in by_panel and t[0] in torso:
                by_panel[s[0]].append((raw.edge(s).length(),raw.edge(t).length()))
    discrepancies = []
    for pairs in by_panel.values():
        if len(pairs)<2:
            continue
        lengths = np.array(pairs)
        totals = lengths.sum(axis=0)
        if min(totals)<=1e-8:
            continue
        fractions = lengths/totals
        discrepancies.append(float(abs(fractions[:,0]-fractions[:,1]).sum()/2))
    return float(np.mean(discrepancies)) if discrepancies else None


def choose_segment_order(predecessors, caps, fallback):
    errors = {k:segment_fraction_error(cut,caps) for k,cut in predecessors.items()}
    if any(v is None for v in errors.values()):
        return fallback,errors
    return min(errors,key=lambda k:(round(errors[k],8),k!=fallback)),errors


def opening(raw, name, torso, arm, *, floor_tolerance_mm=1e-4):
    if not np.isfinite(floor_tolerance_mm) or floor_tolerance_mm < 0:
        raise ValueError("Expected a finite nonnegative sleeve-floor tolerance")
    panel = raw.panels[name]
    partners = {s[1]: t for stitch in raw.stitches for s,t in ((stitch.a,stitch.b),(stitch.b,stitch.a))
                if s[0]==name}
    edges = [i for i,t in partners.items() if t[0] in torso]
    used = Counter(v for i in edges for v in panel.endpoints[i])
    ends = [v for v,n in used.items() if n==1]
    if (len(ends)!=2 or len(used)!=len(edges)+1 or any(n>2 for n in used.values()) or
            any(e.kind!="line" for j,e in enumerate(panel.edges) if j not in edges)):
        return None
    hems = [j for j,(a,b) in enumerate(panel.endpoints) if a not in used and b not in used
            and abs(panel.vertices[a,0]-panel.vertices[b,0])<1e-6
            and abs(panel.vertices[a,1]-panel.vertices[b,1])>1e-5]
    if len(hems)!=1:
        return None
    hem = hems[0]
    hem_vertices = set(panel.endpoints[hem])
    origin = panel.vertices[panel.endpoints[hem][0],0]
    near,top = sorted(ends,key=lambda k:abs(panel.vertices[k,0]-origin))
    xy = panel.vertices
    if (xy[near,0]-origin)*(xy[top,0]-origin)<=0:
        return None
    span = abs(xy[top,0]-xy[near,0])
    reach = abs(xy[near,0]-origin)
    if reach<50-floor_tolerance_mm or arm<=span:
        return None
    # Walk from the cap to the hem on the shoulder side, including a standing-shoulder ledge.
    ledge = []
    visited = set(used)
    v = top
    while v not in hem_vertices:
        next_vertices = [t for i,ends_i in enumerate(panel.endpoints) if i not in edges and v in ends_i
                         for t in ends_i if t not in visited]
        if len(next_vertices)!=1:
            return None
        v = next_vertices[0]
        visited.add(v)
        if v not in hem_vertices:
            ledge.append(v)
    if len(set(used)|set(ledge)|hem_vertices)!=len(xy):
        return None
    allowance = cuff_depth(raw,partners[hem],{name},True) if hem in partners else 0.
    k = ((50. if reach < 50-1e-4 else reach)+allowance)/(arm-span)
    return dict(edges=edges,partners=partners,vertices=list(used),top=top,near=near,
                ledge=ledge,hem_x=origin,span=span,allowance=allowance,clamped=bool(reach<=50+1e-4),
                fraction=k,sign=np.sign(xy[near,0]-origin))


def plain_reference_interval(raw, caps, arm, reach_mm, *, floor_tolerance_mm=1e-4):
    """A right-front dimension rounded to millimetres bounds a latent sleeve length."""
    if not isinstance(reach_mm, int) or reach_mm < 50:
        raise ValueError("Expected a right-front plain sleeve dimension of at least 50 whole millimetres")
    return plain_range_interval(raw, caps, arm, max(50., reach_mm - .5), reach_mm + .5, floor_tolerance_mm=floor_tolerance_mm)


def plain_range_interval(raw, caps, arm, lower_mm, upper_mm, *, floor_tolerance_mm=1e-4):
    """Map an interval of plain-reference reaches to native sleeve-length bounds."""
    if not (np.isfinite(lower_mm) and np.isfinite(upper_mm) and 50 <= lower_mm <= upper_mm):
        raise ValueError("Invalid plain-reference reach interval")
    torso = {t[0] for s,t in caps}
    name = "right_sleeve_f"
    if name not in {s[0] for s,t in caps}:
        return None
    fit = opening(raw,name,torso,arm,floor_tolerance_mm=floor_tolerance_mm)
    if not fit:
        return None
    length = sum(raw.panels[name].edges[i].length() for i in fit["edges"])
    plain_length = sum(raw.edge(fit["partners"][i]).length() for i in fit["edges"])
    if length <= 0:
        return None
    span = fit["span"] * plain_length / length
    if span >= arm:
        return None
    low = 0. if lower_mm == 50 else (lower_mm + fit["allowance"]) / (arm - span)
    high = (upper_mm + fit["allowance"]) / (arm - span)
    return low, high


def whole_openings(raw, fallback, caps, arm, *, plain=True, factor=1., keep_floor=False, primary_only=False,
                   length_evidence=None, program_bounds=False, project_evidence=False, floor_tolerance_mm=1e-4):
    """Use unchanged paper and stitch topology. Fall back per unsupported panel."""
    torso = {t[0] for s,t in caps}
    fits = {s[0]:opening(raw,s[0],torso,arm,floor_tolerance_mm=floor_tolerance_mm) for s,t in caps}
    primary = dict(s for s,t in caps)
    result = fallback.copy()
    details = {}
    for name,fit in fits.items():
        if fit is None:
            continue
        original = raw.panels[name]
        dest = result.panels[name]
        length = sum(original.edges[i].length() for i in fit["edges"])
        target = sum(raw.edge(fit["partners"][i]).length() for i in fit["edges"]) if plain else length
        if length<=1e-6 or target<=1e-6:
            continue
        scale = factor*target/length
        available = arm-scale*fit["span"]
        low = 0. if fit["clamped"] else fit["fraction"]
        high = fit["fraction"]
        # A joined front or back with an observable length can resolve a clamped half.
        if fit["clamped"]:
            for peer in {t[0] for t in fit["partners"].values()}:
                other = fits.get(peer)
                if other and not other["clamped"] and other["fraction"]<=high+1e-6:
                    low = high = min(high,other["fraction"])
                    break
            if program_bounds:
                # Published sleeve fraction range and the cuff's 70% length cap.
                lo = max(low, .1, fit["allowance"] / (.7 * arm))
                hi = min(high, 1.15)
                if lo <= hi:
                    low, high = lo, hi
                if length_evidence is not None:
                    lo, hi = max(low,length_evidence[0]), min(high,length_evidence[1])
                    if lo <= hi:
                        low, high = lo, hi
                    elif project_evidence:
                        # An inconsistent source interval still selects the nearest feasible endpoint.
                        endpoint = high if length_evidence[0] > high else low
                        low = high = endpoint
        lower,upper = sorted(max(50.,v*available-fit["allowance"]) for v in (low,high))
        reach = lower if keep_floor and fit["clamped"] else (lower+upper)/2
        near,top = fit["near"],fit["top"]
        xy = original.vertices
        # Fix the top height and the inferred longitudinal position of the near endpoint.
        shift = np.array([fit["hem_x"]+fit["sign"]*reach-scale*xy[near,0],
                          (1-scale)*xy[top,1]])
        dest.vertices[:] = xy
        vertices = fit["vertices"]
        dest.vertices[vertices] = scale*xy[vertices]+shift
        if fit["ledge"]:
            dest.vertices[fit["ledge"]] += dest.vertices[top]-xy[top]
        for i in fit["edges"]:
            for j,pt in enumerate(original.edges[i].pts[1:-1],1):
                dest.edges[i].pts[j] = scale*pt+shift
        dest.sync_edges()
        if primary_only and len(fit["edges"])>1:
            # Give the previous primary curve the longitudinal placement of the full
            # construction. Leave its arclength, adjacent segments and ledge as before.
            index = primary[name]
            ends = list(dest.endpoints[index])
            anchor = min(ends,key=lambda v:abs(xy[v,0]-fit["hem_x"]))
            old = fallback.panels[name]
            translation = dest.vertices[anchor]-old.vertices[anchor]
            dest.vertices[:] = old.vertices
            dest.vertices[ends] += translation
            for j in fit["edges"]:
                for t,pt in enumerate(old.edges[j].pts[1:-1],1):
                    dest.edges[j].pts[t] = pt.copy()
                    if j==index:
                        dest.edges[j].pts[t] += translation
            dest.sync_edges()
        details[name] = dict(edges=len(fit["edges"]),ledge=len(fit["ledge"]),clamped=fit["clamped"],
                             interval_mm=[lower,upper])
    return result,details
