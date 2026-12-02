"""Place resized cuff flounces relative to their bands and replay the sleeve gap."""

from copy import deepcopy
from functools import cache

import numpy as np
from measure_cuff_placement import coords
from scipy.spatial.transform import Rotation

from sewable.core.pattern import load_garmentcode


def bounds(points):
    lo, hi = points.min(axis=0), points.max(axis=0)
    mid = (lo + hi) / 2
    return mid, np.array([mid[0], hi[1], mid[2]])


def direction(a, b):
    d = a - b
    if np.linalg.norm(d) < 1e-8:
        raise ValueError("Undefined native sleeve gap direction")
    return d / np.linalg.norm(d)


def align_flounces(source, graded):
    out = deepcopy(graded)
    a, b = source["pattern"]["panels"], out["pattern"]["panels"]
    for side in ("left", "right"):
        for half in ("f", "b"):
            band = f"sl_{side}_cuff_{half}"
            flounce = f"sl_{side}_cuff_skirt_{half}"
            if flounce not in a:
                continue
            move = coords(b[band], "XYZ").mean(0) - coords(a[band], "XYZ").mean(0)
            old = coords(a[flounce], "XYZ").mean(0)
            new = coords(b[flounce], "XYZ").mean(0)
            b[flounce]["translation"] = (
                np.array(b[flounce]["translation"]) + old + move - new
            ).tolist()
    return out


def move_sleeves(source, relative, *, cap_mode='unchanged', axes='XYZ'):
    if cap_mode not in ('unchanged', 'anchor', 'follow'):
        raise ValueError('Unknown cap placement rule')
    out = deepcopy(relative)
    pa, pb = [load_garmentcode(s, derive_flip=False) for s in (source, relative)]
    unit = 1000 / source["properties"]["units_in_meter"]

    @cache
    def points(which, name, index):
        panel = (pa, pb)[which].panels[name]
        xy = np.array([panel.edges[index].point(t) for t in np.linspace(0, 1, 33)])
        rot = Rotation.from_euler(axes, panel.placement["rotation"], degrees=True)
        return (
            rot.apply(np.column_stack((xy, np.zeros(len(xy)))))
            + panel.placement["translation"]
        )

    for side in ("left", "right"):
        sleeve = {f"{side}_sleeve_{h}" for h in ("f", "b")}
        component = {n for n in pa.panels if n.startswith(f"sl_{side}_cuff_")} | sleeve
        refs = [set(), set()]
        for row in source["pattern"]["stitches"]:
            a, b = row[:2]
            for s, t in ((a, b), (b, a)):
                if s["panel"] not in sleeve or t["panel"] in component:
                    continue
                for pool, ref in zip(refs, (s, t), strict=True):
                    n, j = ref["panel"], ref["edge"]
                    if pa.panels[n].meta.get("reversed"):
                        j = len(pa.panels[n].edges) - 1 - j
                    pool.add((n, j))
        if not all(refs):
            raise ValueError("Missing sleeve-to-bodice interface")
        (cap, cap_top), (_, body_top) = [
            bounds(np.vstack([points(0, n, j) for n, j in group])) for group in refs
        ]
        centers = [
            bounds(
                np.vstack(
                    [
                        points(which, n, j)
                        for n in component
                        for j in range(len(pa.panels[n].edges))
                    ]
                )
            )[0]
            for which in (0, 1)
        ]
        new_cap, new_top = cap, cap_top
        if cap_mode != "unchanged":
            new_cap, new_top = bounds(np.vstack([points(1,n,j) for n,j in refs[0]]))
        shift = cap_top - new_top
        if cap_mode != "anchor":
            u = direction(cap, centers[0])
            v = direction(new_cap, centers[1])
            signed_gap = float((body_top - cap_top) @ u)
            shift = shift + signed_gap * (u - v)
        shift = shift / unit
        for n in component:
            panel = out["pattern"]["panels"][n]
            panel["translation"] = (np.array(panel["translation"]) + shift).tolist()
    return out
