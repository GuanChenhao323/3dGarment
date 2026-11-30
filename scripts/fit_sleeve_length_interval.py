"""Recover the range of length fractions allowed by a capped, uncuffed sleeve draft."""

import numpy as np
from select_native_cap_anchor import costs


def panel_measurement(raw, cap, arm):
    name, i = cap
    panel = raw.panels[name]
    if len(panel.edges) != 4 or any(e.kind != "line" for j,e in enumerate(panel.edges) if j != i):
        return None
    ends = list(panel.endpoints[i])
    distal = [j for j,v in enumerate(panel.endpoints) if set(v).isdisjoint(ends)]
    if len(distal) != 1 or any((name,distal[0]) in (s.a,s.b) for s in raw.stitches):
        return None
    hem = panel.vertices[list(panel.endpoints[distal[0]])]
    endpoints = panel.vertices[ends]
    if abs(hem[0,0]-hem[1,0]) > 1e-6:
        return None
    offsets = endpoints[:,0] - hem[0,0]
    if offsets[0]*offsets[1] <= 0 or abs(np.diff(abs(offsets))[0]) < 1e-6:
        return None
    near = int(np.argmin(abs(offsets)))
    top = endpoints[1-near]
    if np.min(abs(hem[:,1]-top[1])) > 1e-5:
        return None
    length = abs(offsets[near])
    available = arm - abs(offsets[0] - offsets[1])
    if length < 50-1e-5 or available <= 0:
        return None
    hi = length / available
    lo = hi if length > 50+1e-5 else 0.
    return dict(lo=lo, hi=hi, near=near, hem_x=hem[0,0], sign=np.sign(offsets[near]), top_y=top[1])


def fit_length_interval(raw, candidate, caps, arm):
    measures = {s: panel_measurement(raw,s,arm) for s,t in caps}
    by_name = {s[0]:s for s in measures}
    cut = candidate.copy()
    intervals = {}
    for s, m in measures.items():
        if m is None:
            continue
        name,i = s
        peers = {by_name[p[0]] for st in raw.stitches for p,q in ((st.a,st.b),(st.b,st.a))
                 if q[0]==name and p[0] in by_name and p[0]!=name}
        constraints = [m] + [measures[p] for p in peers if measures[p] is not None]
        lo,hi = max(z["lo"] for z in constraints), min(z["hi"] for z in constraints)
        if lo > hi + 1e-6:
            continue
        panel = cut.panels[name]
        ends = list(panel.endpoints[i])
        near = m["near"]
        xy = panel.vertices[ends]
        available = arm - abs(xy[0,0]-xy[1,0])
        if available <= 0:
            continue
        limits = np.maximum(50.,np.array([min(lo,hi),hi])*available)
        # The midpoint minimizes the largest longitudinal placement error over the interval.
        x = m["hem_x"] + m["sign"] * limits.mean()
        shift = np.array([x-xy[near,0], m["top_y"]-xy[1-near,1]])
        panel.vertices[ends] += shift
        for pt in panel.edges[i].pts[1:-1]:
            pt += shift
        panel.sync_edges()
        intervals[name] = limits.tolist()
    return cut, intervals


def choose_equalization_order(predecessors, caps, arm):
    """Rank putative intact gathers before equalizing; prefer direct editing on exact ties."""
    scores = {}
    for action, raw in predecessors.items():
        admissible = sum(panel_measurement(raw,s,arm) is not None for s,t in caps)
        residual = costs(raw,caps)
        scores[action] = [-admissible, round(residual["guides"],8), round(residual["seams"],8)]
    ranked = min(scores, key=lambda k:(scores[k], k!="direct"))
    preserved = "direct" if scores.get("direct", [0])[0] == -len(caps) else ranked
    return ranked, preserved, scores
