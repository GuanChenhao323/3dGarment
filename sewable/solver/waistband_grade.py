"""Native straight-waistband edits and compact height records in millimetres."""

import math
from copy import deepcopy

import numpy as np

from sewable.core.pattern import load_garmentcode

BANDS = {"wb_front", "wb_back"}
PANELS = BANDS | {"skirt_front", "skirt_back"}


def edit(spec, delta_mm):
    out = deepcopy(spec)
    distance = delta_mm * spec["properties"]["units_in_meter"] / 1000
    for name, panel in out["pattern"]["panels"].items():
        panel["translation"][1] -= distance
        if name in BANDS:
            ys = [v[1] for v in panel["vertices"]]
            top = np.argsort(ys)[-2:]
            for i in top:
                panel["vertices"][i][1] += distance
    return out


def skirt_sides(spec):
    """Find the four hip-line endpoints and their waist-to-hip depths in millimetres."""
    pattern = load_garmentcode(spec)
    if not {"skirt_front", "skirt_back"} <= pattern.panels.keys():
        return None
    depths = []
    for name, partner, scale in (
        ("skirt_front", "skirt_back", 1.0),
        ("skirt_back", "skirt_front", 1.05),
    ):
        panel = pattern.panels[name]
        waist = set()
        sides = set()
        for stitch in pattern.stitches:
            for (p, i), (q, _) in ((stitch.a, stitch.b), (stitch.b, stitch.a)):
                if p == name:
                    if q in BANDS:
                        waist.update(panel.endpoints[i])
                    elif q == partner:
                        sides.add(i)
        local = []
        for i in sorted(sides):
            a, b = panel.endpoints[i]
            if panel.edges[i].kind != "quadratic" or (a in waist) == (b in waist):
                continue
            top, bottom = (a, b) if a in waist else (b, a)
            local.append(
                (
                    name,
                    bottom,
                    (panel.vertices[top, 1] - panel.vertices[bottom, 1]) / scale,
                )
            )
        if len(local) != 2:
            return None
        depths.extend(local)
    return depths


def skirt_level(spec, body, allow_one_outlier=False):
    sides = skirt_sides(spec)
    if sides is None:
        return None
    depths = sorted(s[2] for s in sides)
    if allow_one_outlier and np.ptp(depths) > 1:
        compatible = [d for d in (depths[:-1], depths[1:]) if np.ptp(d) <= 1]
        if len(compatible) == 1:
            depths = compatible[0]
    if min(depths) <= 0 or np.ptp(depths) > 1:
        return None
    pattern = load_garmentcode(spec)
    band_heights = [np.ptp(pattern.panels[n].vertices[:, 1]) for n in BANDS]
    return (np.median(depths) + np.median(band_heights)) / (10 * body["hips_line"])


def opening_and_dart_depths(pattern, body):
    opening = 0.0
    darts = {"skirt_front": [], "skirt_back": []}
    for stitch in pattern.stitches:
        a, b = stitch.a, stitch.b
        for side, other in ((a, b), (b, a)):
            if side[0] in darts and other[0] in BANDS:
                opening += pattern.edge(side).length()
        name = a[0]
        if name not in darts or b[0] != name:
            continue
        panel = pattern.panels[name]
        ea, eb = panel.edges[a[1]], panel.edges[b[1]]
        if (
            ea.kind == eb.kind == "line"
            and len(set(panel.endpoints[a[1]]) & set(panel.endpoints[b[1]])) == 1
            and abs(ea.length() - eb.length()) <= 1
        ):
            darts[name].append((ea.length() + eb.length()) / 2)
    span = body["hips"] - body["waist"]
    from_opening = (
        body["hips_line"] * (10 * body["hips"] - opening) / span
        if span > 0 and opening > 0
        else None
    )
    candidates = []
    for name, lengths in darts.items():
        if name == "skirt_front" and len(lengths) == 2:
            candidates.extend(x / 0.8 for x in lengths)
        elif name == "skirt_back" and len(lengths) == 4:
            candidates.extend(
                x / k for x, k in zip(sorted(lengths), (0.81, 0.81, 0.9, 0.9))
            )
    from_darts = (
        float(np.median(candidates)) if candidates and np.ptp(candidates) <= 1 else None
    )
    return from_opening, from_darts


def split_level(spec, body):
    """Invert the graded dart spacing recorded by the band's collinear lower vertices."""
    depths = []
    heights = []
    unit = 1000 / spec["properties"]["units_in_meter"]
    for name in sorted(BANDS):
        xy = np.asarray(spec["pattern"]["panels"][name]["vertices"]) * unit
        heights.append(np.ptp(xy[:, 1]))
        xs = np.sort(xy[abs(xy[:, 1] - np.min(xy[:, 1])) < 1e-5, 0])
        back = name == "wb_back"
        offsets = np.array([-1.25, -0.75, 0.75, 1.25] if back else [-1.0, 1.0])
        if len(xs) != 2 + len(offsets) or xs[-1] <= xs[0]:
            continue
        fractions = (xs[1:-1] - xs[0]) / (xs[-1] - xs[0]) - 0.5
        if np.any(offsets * fractions <= 0):
            continue
        half_spacing = body["bum_points" if back else "bust_points"] / 2
        opening = half_spacing * offsets / fractions
        hips, waist = body["hip_back_width"], body["waist_back_width"]
        if not back:
            hips, waist = body["hips"] - hips, body["waist"] - waist
        if hips <= waist:
            continue
        depths.extend(10 * body["hips_line"] * (hips - opening) / (hips - waist))
    if not depths or np.ptp(depths) > 1:
        return None
    hip = 10 * body["hips_line"]
    depth = np.median(depths)
    return (depth + np.median(heights)) / hip if 0 < depth <= hip + 1e-6 else None


def independent_level(spec, body, mode):
    if mode == "trousers":
        pattern = load_garmentcode(spec)
        depths = []
        for side, scale in (("f", 1.0), ("b", 1.1)):
            for leg, opposite in (("r", "l"), ("l", "r")):
                name, partner = (
                    "pant_" + side + "_" + leg,
                    "pant_" + side + "_" + opposite,
                )
                if name not in pattern.panels:
                    return None
                panel = pattern.panels[name]
                waist, crotch = set(), set()
                for stitch in pattern.stitches:
                    for (p, i), (q, _) in ((stitch.a, stitch.b), (stitch.b, stitch.a)):
                        if p == name and q in BANDS:
                            waist.update(panel.endpoints[i])
                        if p == name and q == partner and panel.edges[i].kind == "line":
                            crotch.add(i)
                edges = [
                    i
                    for i in crotch
                    if len(waist.intersection(panel.endpoints[i])) == 1
                ]
                if len(edges) != 1:
                    return None
                a, b = panel.endpoints[edges[0]]
                top, bottom = (a, b) if a in waist else (b, a)
                depths.append(
                    (panel.vertices[top, 1] - panel.vertices[bottom, 1])
                    / (0.55 * scale)
                )
        if min(depths) <= 0 or np.ptp(depths) > 1:
            return None
        h = np.median([np.ptp(pattern.panels[n].vertices[:, 1]) for n in BANDS])
        return (h + np.median(depths)) / (10 * body["hips_line"])
    if mode == "splits":
        return split_level(spec, body)
    if not skirt_sides(spec):
        return None
    pattern = load_garmentcode(spec)
    height = np.median([np.ptp(pattern.panels[n].vertices[:, 1]) for n in BANDS])
    hip = 10 * body["hips_line"]
    opening, darts = opening_and_dart_depths(pattern, body)
    if mode in ("opening", "darts"):
        selected = opening if mode == "opening" else darts
    else:
        side = skirt_level(spec, body, True)
        depths = sorted(
            v
            for v in (opening, darts, None if side is None else side * hip - height)
            if v is not None
        )
        if len(depths) < 2:
            return None
        if mode in ("mean", "median"):
            selected = np.mean(depths) if mode == "mean" else np.median(depths)
        elif np.ptp(depths) <= 1:
            selected = np.median(depths)
        else:
            pairs = [(x, y) for x, y in zip(depths, depths[1:]) if y - x <= 1]
            selected = np.mean(pairs[0]) if len(pairs) == 1 else None
    return (
        (selected + height) / hip
        if selected is not None and 0 < selected <= hip + 1e-6
        else None
    )


def fit_edit(
    spec,
    delta_mm,
    body,
    *,
    use_skirt=False,
    allow_one_outlier=False,
    depth_evidence=None,
):
    """Change band height along the fitted waist-to-hip profile visible in the cuts."""
    out = edit(spec, delta_mm)
    panels = spec["pattern"]["panels"]
    spans = {}
    for name in sorted(BANDS):
        vertices = np.asarray(panels[name]["vertices"], dtype=float)
        upper = np.argsort(vertices[:, 1])[-2:]
        spans[name] = float(np.ptp(vertices[upper, 0]))
    total = sum(spans.values())
    f0 = body["hip_back_width"] / body["hips"]
    f1 = body["waist_back_width"] / body["waist"]
    if abs(f1 - f0) < 1e-8 or min(spans.values()) <= 0:
        return out
    fraction = spans["wb_back"] / total
    level = float(np.clip((fraction - f0) / (f1 - f0), 0, 1))
    # At the waist the unobserved, unclamped rise is ambiguous. Hold circumference.
    unclamped = level
    if level >= 1 - 1e-8:
        if depth_evidence is not None and delta_mm < 0:
            unclamped = independent_level(spec, body, depth_evidence)
        else:
            unclamped = (
                skirt_level(spec, body, allow_one_outlier)
                if use_skirt and delta_mm < 0
                else None
            )
        if unclamped is None or unclamped < 1 - 1e-8:
            return out
    new_level = float(np.clip(unclamped + delta_mm / (10 * body["hips_line"]), 0, 1))
    if new_level == level:
        return out
    circumference = lambda u: body["hips"] + u * (body["waist"] - body["hips"])
    new_total = total * circumference(new_level) / circumference(level)
    new_back = new_total * (f0 + new_level * (f1 - f0))
    for name, width in (("wb_back", new_back), ("wb_front", new_total - new_back)):
        panel = out["pattern"]["panels"][name]
        for vertex in panel["vertices"]:
            vertex[0] *= width / spans[name]
        panel["translation"][0] -= (width - spans[name]) / 2
    return out


def height(spec):
    points = np.asarray(spec["pattern"]["panels"]["wb_front"]["vertices"])
    return float(np.ptp(points[:, 1]) * 1000 / spec["properties"]["units_in_meter"])


def quantize(value, unit):
    return math.floor(value / unit + 0.5 + 1e-8)


def undo_distance(observed, record, unit, modulus):
    received = quantize(observed, unit)
    difference = (record - received + modulus // 2) % modulus - modulus // 2
    return difference * unit


def pivot_correction(observed, distance, parity):
    # GarmentCode moves the positive-height pivot to integer native centimetres.
    estimated = (observed + distance) / 10
    target = math.floor(estimated)
    if parity is not None and target % 2 != parity:
        target += 1 if estimated - target >= 0.5 else -1
    return distance - 10 * (target - math.floor(observed / 10))


def check_band(spec):
    """The native grade acts on the two straight band panels in centimetres."""
    if spec["properties"]["units_in_meter"] != 100:
        raise ValueError("Expected GarmentCode native centimetres")
    panels = spec["pattern"]["panels"]
    for name in BANDS:
        panel = panels.get(name)
        if not panel:
            raise ValueError("Missing straight waistband panel " + name)
        xy = np.asarray(panel["vertices"], dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 4 or not np.isfinite(xy).all():
            raise ValueError("Invalid waistband vertices")
        if any(e.get("curvature") for e in panel["edges"]):
            raise ValueError("Expected straight waistband edges")
        top = xy[np.isclose(xy[:, 1], xy[:, 1].max(), atol=1e-7, rtol=0)]
        if len(top) != 2 or np.ptp(top[:, 0]) <= 0 or np.ptp(xy[:, 1]) <= 0:
            raise ValueError("Expected two upper corners and a positive band height")
        is_bottom = np.isclose(xy[:, 1], xy[:, 1].min(), atol=1e-7, rtol=0)
        bottom = xy[is_bottom]
        if (
            len(bottom) + 2 != len(xy)
            or len(bottom) < 2
            or not np.allclose(
                [bottom[:, 0].min(), bottom[:, 0].max()],
                sorted(top[:, 0]),
                atol=1e-7,
                rtol=0,
            )
        ):
            raise ValueError(
                "Expected a rectangular straight band with a horizontal lower edge"
            )


def height_record(source):
    check_band(source)
    h = height(source)
    return bytes([(int(h // 10) % 2) << 6 | (quantize(h, 0.5) % 61)])


def reverse_recorded_grade(received, record, body):
    """Reverse a known small height substitution on the received full-precision cut."""
    check_band(received)
    if len(record) != 1 or record[0] >= 128 or (record[0] & 63) >= 61:
        raise ValueError("Invalid compact waistband record")
    cur = height(received)
    residue, parity = record[0] & 63, record[0] >> 6
    distance = undo_distance(cur, residue, 0.5, 61) + 0.5 * quantize(cur, 0.5) - cur
    pants = "pant_f_r" in received["pattern"]["panels"]
    # Quantization can place the inferred height on the adjacent side of the
    # native integer-centimetre pivot. Its parity resolves the vertical placement.
    out = fit_edit(
        received,
        distance,
        body,
        use_skirt=True,
        depth_evidence="trousers" if pants else None,
    )
    adjustment = (
        pivot_correction(cur, distance, parity)
        * out["properties"]["units_in_meter"]
        / 1000
    )
    for panel in out["pattern"]["panels"].values():
        panel["translation"][1] += adjustment
    return out
