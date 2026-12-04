"""Reflect corresponding sleeve curves in the native bilateral panel charts."""

import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from export_repair_spec import native_edges
from semantic_sleeve_edit import emphasize
from test_paired_release_grading import score

from sewable.core.pattern import load_garmentcode


def mirror(doc, trusted):
    if trusted not in ("left", "right", "average"):
        raise ValueError("Unknown bilateral repair")
    pat = load_garmentcode(doc)
    flip = np.array([-1.0, 1.0])
    for half in ("f", "b"):
        left = pat.panels["left_sleeve_" + half]
        right = pat.panels["right_sleeve_" + half]
        if len(left.edges) != len(right.edges):
            return None
        original_left = [np.asarray(e.pts).copy() for e in left.edges]
        original_right = [
            np.asarray(e.pts)[::-1].copy() * flip for e in reversed(right.edges)
        ]
        for i, (l, r) in enumerate(zip(left.edges, reversed(right.edges))):
            if l.kind != r.kind or l.kind not in ("line", "quadratic", "cubic"):
                return None
            a, b = original_left[i], original_right[i]
            reference = (
                a if trusted == "left" else b if trusted == "right" else (a + b) / 2.0
            )
            for panel, j, edge, points in (
                (left, i, l, reference),
                (right, len(right.edges) - 1 - i, r, reference[::-1] * flip),
            ):
                for v, pos in zip(panel.endpoints[j], (points[0], points[-1])):
                    panel.vertices[v] = pos
                for n in range(1, len(points) - 1):
                    edge.pts[n] = points[n].copy()
        left.sync_edges()
        right.sync_edges()
    encoded, _ = native_edges(doc, pat)
    result = deepcopy(doc)
    for name in ("left_sleeve_f", "left_sleeve_b", "right_sleeve_f", "right_sleeve_b"):
        result["pattern"]["panels"][name] = encoded["pattern"]["panels"][name]
    return result


def select_side(readings, flag):
    if flag is None:
        return None
    if readings["left"] != readings["right"]:
        return "left" if readings["left"] == flag else "right"
    # Without a disagreement, symmetric averaging treats both sides equally.
    return "average"


def evaluate_mirrors(
    doc,
    evidence,
    actual,
    future,
    arm,
    source_flag,
    model,
    packet,
    declared,
    output,
    methods,
):
    rows = []
    with TemporaryDirectory(dir=output) as td:
        workspace = Path(td)
        cache = {}
        for method in methods:
            flag = choice = bits = amount = None
            if evidence:
                sides, _, whole = evidence
                if method.startswith("trust_"):
                    choice = method.removeprefix("trust_")
                    flag, bits = sides[choice], 0
                elif method == "received_ruler":
                    choice, flag, bits = "average", whole, 0
                elif method == "query_when_split":
                    ask = sides["left"] != sides["right"]
                    flag, bits = (source_flag, 1) if ask else (whole, 0)
                elif method == "source_ruler_bit":
                    flag, bits = source_flag, 1
                elif method == "source_model_bit":
                    flag, bits = model, int(model is not None)
                elif method == "source_model_packet":
                    flag, bits, amount = model, packet[1], packet[0]
                elif method == "declared_ratio":
                    flag, amount = declared > 1.0, declared
                if choice is None:
                    choice = select_side(sides, flag)
            key = (choice, flag, amount)
            if method == "unchanged":
                fixed = edited = doc
            elif choice is None:
                fixed = edited = None
            elif key not in cache:
                fixed = mirror(doc, choice)
                edited = fixed
                if fixed is not None and flag:
                    src, dest = workspace / "cut.json", workspace / "edit.json"
                    src.write_text(json.dumps(fixed))
                    emphasize(src, arm, dest, flag, authored_q=amount)
                    edited = json.loads(dest.read_text())
                    dest.unlink()
                cache[key] = (fixed, edited)
            else:
                fixed, edited = cache[key]
            rp = score(fixed, actual)["full"]
            ep = score(edited, future)["full"] if future is not None else 0
            rows.append(
                {
                    "method": method,
                    "available": int(doc is not None),
                    "selected": None if flag is None else int(flag),
                    "source_bits": bits,
                    "target_q": amount,
                    "left_reads_gather": None if not evidence else int(sides["left"]),
                    "right_reads_gather": None if not evidence else int(sides["right"]),
                    "repair": rp,
                    "edit": ep,
                    "joint": rp * ep,
                }
            )
    return rows
