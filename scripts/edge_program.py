"""Lossless paired serialization for a seam-order ablation on cyclic SGSL records."""

import json
import math

from sewable.gen.data import build_messages
from sewable.gen.stitch_program import _unique, compact, decode, expand

ORDERS = ("links_first", "shapes_first")
ARMS = ("geometry", "program")
SYSTEM = (
    "Draw the garment as JSON. Write names in panel order, then links and shapes "
    "in the learned order. One links row per panel, one slot per boundary edge. "
    "0 is free. Negative codes open a seam: -1 or -2 for A first, -3 or -4 for B first, "
    "even for flip. A positive integer closes the kth most recently opened seam still pending, "
    "starting at 1. When including rules replace every opener by [code,rule]. "
    "Rule is 0 for equal, or [kind,side,value] for ease or gather with side 0 for A, "
    "1 for B. Each shapes row is [vertices,curves,placement] in SGSL millimetres."
)


def prompt(image, target=None):
    return build_messages("img2pat", image=image, system=SYSTEM, target=target)


def validate_layout(arm, order):
    if arm not in ARMS or order not in ORDERS:
        raise ValueError("Unknown serialization")


def encode(g, arm, order):
    """First occurrences introduce seams. Later occurrences remove one live pointer."""
    validate_layout(arm, order)
    keys = {"meta", "panels", "stitches"} | (
        {"relations"} if arm == "program" else set()
    )
    if set(g) != keys:
        raise ValueError("Unexpected SGSL fields")
    names = [p["name"] for p in g["panels"]]
    if len(set(names)) != len(names) or not names:
        raise ValueError("Repeated panel")
    shapes = []
    slots = {}
    for p in g["panels"]:
        if set(p) != {"name", "verts", "edges", "place"}:
            raise ValueError("Unsupported panel")
        shapes.append([p["verts"], p["edges"], p["place"]])
        for j in range(len(p["edges"])):
            slots[(p["name"], j)] = None
    stitches = g["stitches"]
    if stitches != sorted(stitches):
        raise ValueError("Expected sorted stitches")
    rules = g.get("relations", [0] * len(stitches))
    expand({k: v for k, v in g.items() if k != "relations"}, rules)
    for i, (a, b, f) in enumerate(stitches):
        for side, ref in enumerate((a, b)):
            if tuple(ref) not in slots:
                raise ValueError("Bad address")
            slots[tuple(ref)] = (i, side, f)
    rows = []
    live = []
    for p in g["panels"]:
        row = []
        for j in range(len(p["edges"])):
            x = slots[(p["name"], j)]
            if x is None:
                row.append(0)
                continue
            i, side, f = x
            if i in live:
                pos = live.index(i)
                row.append(len(live) - pos)
                live.pop(pos)
            else:
                code = -(1 + side * 2 + int(f))
                live.append(i)
                row.append([code, rules[i]] if arm == "program" else code)
        rows.append(row)
    if live:
        raise ValueError("Unclosed seam")
    obj = {"names": names}
    for k in fields(order):
        obj[k] = rows if k == "links" else shapes
    return compact(obj)


def fields(order):
    return ("links", "shapes") if order == "links_first" else ("shapes", "links")


def open_links(names, rows, arm):
    """Compile the plan without looking at any panel coordinates or arc lengths."""
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(x, str) and x for x in names)
        or len(names) != len(set(names))
        or not isinstance(rows, list)
        or len(rows) != len(names)
        or arm not in ARMS
    ):
        raise ValueError("Invalid panel roster")
    live = []
    pairs = []
    for name, row in zip(names, rows, strict=True):
        if not isinstance(row, list) or not row:
            raise ValueError("Empty boundary")
        for j, slot in enumerate(row):
            here = [name, j]
            if type(slot) is int and slot >= 0:
                if slot:
                    if slot > len(live):
                        raise ValueError("Unavailable seam")
                    other, side, flip, rule = live.pop(-slot)
                    a, b = (here, other) if side else (other, here)
                    pairs.append(([a, b, flip], rule))
                continue
            if arm == "program":
                if not isinstance(slot, list) or len(slot) != 2:
                    raise ValueError("Missing explicit rule")
                code, rule = slot
            else:
                code, rule = slot, 0
            if type(code) is not int or code not in (-1, -2, -3, -4):
                raise ValueError("Bad opener")
            side, flip = divmod(-code - 1, 2)
            live.append((here, side, flip, rule))
    if live or not pairs:
        raise ValueError("Incomplete sewing plan")
    pairs.sort(key=lambda s: s[0])
    stitches, rules = map(list, zip(*pairs, strict=True))
    stub = {"meta": meta(names, stitches), "panels": names, "stitches": stitches}
    expand(stub, rules)
    return stitches, rules


def meta(names, stitches):
    return {
        "units": "mm",
        "n_panels": len(names),
        "n_stitches": len(stitches),
        "compact_mirror": 0,
    }


def point(v, n):
    return (
        isinstance(v, list)
        and len(v) == n
        and all(type(x) in (int, float) and math.isfinite(x) for x in v)
    )


def compile_text(text, arm, order, *, strict=True):
    validate_layout(arm, order)
    doc = json.loads(text, object_pairs_hook=_unique)
    if not isinstance(doc, dict) or list(doc) != ["names", *fields(order)]:
        raise ValueError("Wrong serialization order")
    names, rows, shapes = doc["names"], doc["links"], doc["shapes"]
    stitches, rules = open_links(names, rows, arm)
    panels = []
    if not isinstance(shapes, list) or len(shapes) != len(names):
        raise ValueError("Missing shapes")
    for name, row, shape in zip(names, rows, shapes, strict=True):
        if not isinstance(shape, list) or len(shape) != 3:
            raise ValueError("Expected shape triple")
        verts, edges, place = shape
        if (
            not isinstance(verts, list)
            or not isinstance(edges, list)
            or len(row) != len(verts)
            or len(row) != len(edges)
            or not all(point(v, 2) for v in verts)
            or not point(place, 6)
        ):
            raise ValueError("Shape and boundary disagree")
        panels.append({"name": name, "verts": verts, "edges": edges, "place": place})
    g = {"meta": meta(names, stitches), "panels": panels, "stitches": stitches}
    if arm == "program":
        g["relations"] = rules
    target = compact(g)
    if strict:
        decode(target, arm)
    return target
