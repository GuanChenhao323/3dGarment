"""Recheck paired overlap changes with parity integration and frozen panel assignments."""

import argparse
import math
from itertools import pairwise
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_fidelity import SEALS, M, P, event
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json
from project_stitch_addresses import answers
from score_coupled_images import cohort, displacement
from score_stitch_program import parse_output, reference
from seam_fragments import signature

from sewable.eval.metrics import (
    panel_iou_cd,
    panel_outline,
    polygon_centroid,
    stitch_f1,
)
from sewable.gen.stitch_program import compact

SOURCE = "27eb92c3b364dad3a83528eea475ba93425ea69516b7a8755697db0e182662a7"
DRAW = "31c9ba51db699c016a9cdd43bcf3fbdc1a6bbe408788bf33a446d0708c48a6bd"
SPEC = Path("docs/paired-outline-integral.md")
METHODS = ("raw", "equal", "emitted")
MODES = ("raster", "integral", "fixed")


def overlap(a, b):
    """Integrate the common and combined widths across slabs of constant edge order."""
    start = np.concatenate((a, b)).astype(float)
    end = np.concatenate((np.roll(a, -1, 0), np.roll(b, -1, 0))).astype(float)
    side = np.arange(len(start)) >= len(a)
    if not np.isfinite(start).all():
        raise ValueError("Nonfinite boundary")
    keep = start[:, 1] != end[:, 1]
    x, y = start[keep].T
    dx, dy = (end[keep] - start[keep]).T
    side = side[keep]
    slope = dx / dy
    intercept = x - slope * y
    lower = np.minimum(y, end[keep, 1])
    upper = np.maximum(y, end[keep, 1])
    events = [start[:, 1]]
    # Include intersections between edges of the same outline for even-odd filling.
    for i in range(len(y)):
        common = (
            (lower[:i] < upper[i]) & (upper[:i] > lower[i]) & (slope[:i] != slope[i])
        )
        j = np.flatnonzero(common)
        if not len(j):
            continue
        cross = (intercept[i] - intercept[j]) / (slope[j] - slope[i])
        valid = (cross > np.maximum(lower[i], lower[j])) & (
            cross < np.minimum(upper[i], upper[j])
        )
        events.append(cross[valid])
    levels = np.unique(np.concatenate(events))
    shared = []
    total = []
    for low, high in pairwise(levels):
        h = high - low
        if h <= 1e-11:
            continue
        mid = low + h / 2
        idx = np.flatnonzero((lower < mid) & (upper > mid))
        if not len(idx):
            continue
        xs = x[idx] + slope[idx] * (mid - y[idx])
        order = np.argsort(xs)
        active = side[idx[order]]
        if len(active) % 2 or int(active.sum()) % 2:
            raise ValueError("Odd crossings")
        left = np.cumsum(~active)[:-1] % 2 == 1
        right = np.cumsum(active)[:-1] % 2 == 1
        areas = h * np.diff(xs[order])
        shared.append(float(areas[left & right].sum()))
        total.append(float(areas[left | right].sum()))
    area = math.fsum(total)
    return math.fsum(shared) / area if area else 0.0


def integral(a, b):
    x = overlap(a, b)
    y = overlap(a[:, ::-1], b[:, ::-1])
    if not 0 <= x <= 1 or not 0 <= y <= 1 or abs(x - y) > 1e-8:
        raise ValueError("Axis mismatch")
    return (x + y) / 2, abs(x - y)


def centered(p):
    xy = panel_outline(p)
    return xy - polygon_centroid(xy)


def restore(p, variants, k):
    r = variants[k]
    if "owner" in r:
        r = variants[r["owner"]]
    if r["status"] != "ok" or set(p.panels) != set(r["vertices"]):
        raise ValueError("Unknown result")
    q = p.copy()
    for name, panel in q.panels.items():
        panel.vertices[:] = r["vertices"][name]
        panel.sync_edges()
    dist = displacement(p, q)
    if dist > 10.00001 or abs(dist - r["motion"]) > 1e-7:
        raise ValueError("Movement drift")
    return q, r["operations"]


def measure(text, draw, gt, scores):
    p, ops, _ = parse_output(text, "program")
    shapes = {"raw": p}
    for k in ("equal", "emitted"):
        q, current = restore(p, draw["variants"], k)
        if k == "emitted" and compact(current) != compact(ops):
            raise ValueError("Changed instructions")
        shapes[k] = q
    touched = {h for op in ops if op[0] != "seam_equal" for h, _ in op[1:3]}
    target = {k: centered(v) for k, v in gt.panels.items()}
    n = len(target)
    assignment = {}
    data = {}
    raw = None
    maxerr = 0.0
    for k, q in shapes.items():
        s = scores["program_" + k]
        g = panel_iou_cd(q, gt)
        f = stitch_f1(q, gt, matching=g)
        if (
            round(g["iou_mean"] * M) != s["iou_ppm"]
            or round(f["f1"] * M) != s["f1_ppm"]
        ):
            raise ValueError("Original scores changed")
        cur = {name: other for name, other, _ in g["matching"]["pairs"]}
        if k == "raw":
            raw = cur
        assignment[k] = cur
        areas = {}
        for name, other in sorted(set(cur.items()) | set(raw.items())):
            iou, err = integral(centered(q.panels[name]), target[other])
            maxerr = max(maxerr, err)
            areas[name, other] = iou
        here = math.fsum(areas[pair] for pair in cur.items()) / n
        fixed = math.fsum(areas[pair] for pair in raw.items()) / n
        inside = (
            math.fsum(areas[pair] for pair in raw.items() if pair[0] in touched) / n
        )
        data[k] = {
            "raster": s["iou_ppm"],
            "integral": round(M * here),
            "fixed": round(M * fixed),
            "touched": round(M * inside),
            "elsewhere": round(M * fixed) - round(M * inside),
            "chamfer_um": round(1000 * g["cd_mm_mean"]),
            "rematched": int(cur != raw),
        }
    return {
        "scores": data,
        "axis_error": maxerr,
        "assignment": assignment,
        "swapped": int(assignment["equal"] != assignment["emitted"]),
    }


def diff(r, m, a="emitted", b="equal"):
    return r["scores"][a][m] - r["scores"][b][m]


def tables(rows):
    out = []
    effects = []
    for group, n in (
        ("gain", 22),
        ("loss", 10),
        ("verified_gain", 19),
        ("raster_drop", 15),
    ):
        seq = [
            r
            for r in rows
            if (
                r["event"] == group
                or (
                    r["event"] == "gain"
                    and (
                        (group == "verified_gain" and r["verified"])
                        or (group == "raster_drop" and diff(r, "raster") < 0)
                    )
                )
            )
        ]
        if len(seq) != n:
            raise ValueError("Changed subset")
        for k in MODES:
            d = [diff(r, k) for r in seq]
            out.append(
                {
                    "group": group,
                    "n": n,
                    "method": k,
                    "down": sum(x < 0 for x in d),
                    "equal": d.count(0),
                    "up": sum(x > 0 for x in d),
                    "sum_ppm": sum(d),
                    "worst_ppm": min(d),
                    "best_ppm": max(d),
                    "median_ppm": round(float(np.median(d))),
                    "sign_changes": sum(
                        int(np.sign(x) != np.sign(diff(r, "raster")))
                        for r, x in zip(seq, d, strict=True)
                    ),
                    "both_down": sum(
                        diff(r, "integral") < 0 and diff(r, "fixed") < 0 for r in seq
                    ),
                    "swap": sum(r["swapped"] for r in seq),
                    "raw_swap": sum(
                        any(s["rematched"] for s in r["scores"].values()) for r in seq
                    ),
                    "max_error_e15": math.ceil(
                        max(r["axis_error"] for r in seq) * 1e15
                    ),
                }
            )
        for a, b in (("emitted", "equal"), ("emitted", "raw"), ("equal", "raw")):
            vals = {
                k: sum(diff(r, k, a, b) for r in seq)
                for k in ("fixed", "touched", "elsewhere", "chamfer_um")
            }
            if vals["fixed"] != vals["touched"] + vals["elsewhere"]:
                raise ValueError("Attribution")
            effects.append(
                {
                    "group": group,
                    "n": n,
                    "method": a,
                    "control": b,
                    **vals,
                    "chamfer_worse": sum(diff(r, "chamfer_um", a, b) > 0 for r in seq),
                }
            )
    return {"outline_integral_scores.csv": out, "outline_integral_effects.csv": effects}


def run(root, data, validation, draw, refs, first, published):
    private(root)
    src = root / "paired_fidelity"
    out = root / "outline_integral"
    m, idx = inputs(src, "all", "paired_fidelity")
    dm, df = inputs(draw, "all", "project_stitch_addresses")
    cases, texts, source = answers(data, validation, False)
    if not (
        digest(src / "all/done.json") == SOURCE
        and digest(draw / "all/done.json") == DRAW
        and digest(validation / "graded.json") == SEALS[0]
        and digest(refs) == read(validation / "grade/protocol.json")["reference"]
        and dm["paired"] == digest(data / "paired.json")
        and df["all_source.json"] == digest(draw / "all_source.json")
        and read(draw / "all_source.json") == {"source": source}
    ):
        raise ValueError("Unpaired drawings")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **m["helpers"],
            **dm["helpers"],
            **signature(("paired_fidelity", "project_stitch_addresses")),
        },
        "spec": digest(SPEC),
        "scores": SOURCE,
        "draw": DRAW,
        "metrics": digest(Path("sewable/eval/metrics.py")),
        "refs": digest(refs),
    }
    if not first:
        prev, ff = inputs(out, "all" if published else "first", Path(__file__).stem)
        if prev != stamp:
            raise ValueError("Inconsistent pilot")
    truth = cohort(data, refs)
    rows = []
    counts = {"gain": 0, "loss": 0}
    for i, case in enumerate(cases, 1):
        name = f"case_{i:03d}.json"
        s = checked(src, idx, i)["scores"]
        change = event(s[P], s["program_equal"], "t2")
        if change not in counts:
            continue
        counts[change] += 1
        pilot = counts[change] <= 2
        if first and not pilot:
            continue
        d = checked(draw, df, i)
        ref = truth[i - 1]
        if not (
            d["design"] == case["design_id"] == ref["design_id"]
            and case["garment_id"] == ref["garment_id"]
        ):
            raise ValueError("Changed sample order")
        gt, _ = reference(ref)
        item = measure(texts["program"][i - 1], d["drawings"]["program"], gt, s)
        row = {
            "rank": i,
            "input": [idx[name], df[name]],
            "event": change,
            "verified": s[P]["verified"],
            **item,
        }
        if (
            not first
            and (published or pilot)
            and checked(out, ff, i) != {**row, "source": digest(out / "protocol.json")}
        ):
            raise ValueError("Changed measurement")
        rows.append(row)
    if counts != {"gain": 22, "loss": 10}:
        raise ValueError("Wrong switches")
    t = {} if first else tables(rows)
    if published:
        for k, v in t.items():
            if (
                not render(v)
                == (out / "all" / k).read_bytes()
                == (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed tables")
        print("Verified polygon overlaps on all paired switches")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    saved = {}
    for r in rows:
        name = f"case_{r['rank']:03d}.json"
        record_json(out / name, {**r, "source": digest(out / "protocol.json")})
        saved[name] = digest(out / name)
    finish(out, "first" if first else "all", saved, t)
    for k in t:
        print(k, digest(out / "all" / k))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "validation", "draw", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
