"""Image-only paired comparisons of preferred versus adjustable finished lengths."""

import argparse
import json
from pathlib import Path

import numpy as np
from adjust_metric_edges import draw
from decode_metric_edges import area
from guard_cut_geometry import failures
from metric_contour import ClosureError
from predict_stitch_program import digest, read, record_json
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact, expand

ARMS = ("equal", "measured", "program", "anchor", "robust")
FIELDS = (
    "generation_rejected",
    "iteration",
    "zero_chord",
    "metric",
    "invalid",
    "valid",
    "t1_fail",
    "new_cut",
    "cut_ok",
    "orientation",
    "over_10",
    "motion_um",
    "steps",
)


def generate(obj, values, codes, initial):
    v = dict.fromkeys(FIELDS, 0)
    try:
        q, proof = draw(obj, values, codes)
    except ClosureError as exc:
        v[str(exc)] = 1
        return v, None, {}
    try:
        p = parse_output(compact(q), "geometry")[0]
    except ERRORS:
        v["invalid"] = 1
        return v, None, proof
    ops = expand(obj, codes)
    if q["stitches"] != obj["stitches"] or any(residual(p, t) > 1e-4 for t in ops):
        raise ValueError("Changed metric after serialization")
    issues = failures(p)
    flip = any(
        area(a["verts"]) * area(b["verts"]) <= 0
        for a, b in zip(obj["panels"], q["panels"], strict=True)
    )
    v.update(
        valid=1,
        t1_fail=int(bool(issues)),
        new_cut=int(bool(issues - initial)),
        cut_ok=int(not issues),
        orientation=int(flip),
        over_10=int(proof["motion"] > 10.00001),
        motion_um=round(proof["motion"] * 1000),
        steps=proof["steps"],
    )
    return v, q, proof


def decode(i, d, r):
    if not i == d["rank"] == r["rank"] or r["status"] != d["status"]:
        raise ValueError("Changed design order")
    row = {"rank": i, "drawings": {}, "paths": {}}
    if d["status"] != "ok":
        for a in ARMS:
            row[a] = {**dict.fromkeys(FIELDS, 0), "generation_rejected": 1}
        return row
    g = d["geometry"]
    p = parse_output(compact(g), "geometry")[0]
    initial = failures(p)
    raw = [[float(p.edge(tuple(k)).length()) for k in s[:2]] for s in g["stitches"]]
    codes = {
        "equal": [0] * len(raw),
        "measured": r["measured"],
        "program": r["program"],
        "anchor": r["program"],
        "robust": [t if t != 0 and t[0] == "gather" else 0 for t in r["program"]],
    }
    cache = {}
    for m in ARMS:
        key = (m == "anchor", compact(codes[m]))
        if key not in cache:
            cache[key] = generate(
                g, raw if m == "anchor" else r["lengths"], codes[m], initial
            )
        v, q, path = cache[key]
        row[m] = v
        row["paths"][m] = path
        if q is not None:
            if m == "robust":
                checked = parse_output(compact(q), "geometry")[0]
                if any(residual(checked, t) > 1e-4 for t in expand(q, r["program"])):
                    raise ValueError("Nested interval mismatch")
            row["drawings"][m] = q
    return row


def summarize(rows):
    table = []
    for arm in ARMS:
        if any(sum(r[arm][k] for k in FIELDS[:6]) != 1 for r in rows):
            raise ValueError("Dropped drawing")
        v = {k: sum(r[arm][k] for r in rows) for k in FIELDS}
        moves = [r[arm]["motion_um"] for r in rows if r[arm]["valid"]]
        v["motion_um"] = max(moves, default=0)
        v["median_vertex_um"] = round(np.median(moves)) if moves else ""
        table.append(dict(arm=arm, n=len(rows), **v))
    return table


def run(pred, metrics, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cfg = read(metrics / "sealed.json")
    if (
        cfg["mode"] != "free"
        or cfg["n"] != 500
        or cfg["pred"] != digest(pred / "sealed.json")
        or cfg["data"] != digest(metrics / "lengths.json")
        or cfg["helpers"] != signature(cfg["helpers"])
        or read(pred / "sealed.json")["files"]["draw.json"]
        != digest(pred / "draw.json")
    ):
        raise ValueError("Changed predictions")
    n = 8 if first else 500
    source = read(pred / "draw.json")
    rules = read(metrics / "lengths.json")
    if not len(source) == len(rules) == 500:
        raise ValueError("Wrong split")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(metrics / "sealed.json"),
            "helpers": signature(
                (
                    "metric_contour",
                    "adjust_metric_edges",
                    "decode_metric_edges",
                    "guard_cut_geometry",
                    "score_stitch_program",
                    "probe_mate_length",
                )
            ),
            "schema": digest(Path("sewable/gen/schema.py")),
            "geometry": digest(Path("sewable/core/geometry.py")),
        },
    )
    files = {}
    rows = []
    for i in range(1, n + 1):
        path = out / f"case_{i:03d}.json"
        if not path.exists():
            record_json(
                path, json.loads(compact(decode(i, source[i - 1], rules[i - 1])))
            )
        row = read(path)
        if row["rank"] != i:
            raise ValueError("Changed order")
        rows.append({m: row[m] for m in ARMS})
        files[path.name] = digest(path)
        if i % 25 == 0:
            print("draw", i, flush=True)
    dest = out / ("first" if first else "all")
    dest.mkdir(exist_ok=True)
    write(dest / "summary.csv", summarize(rows))
    record_json(
        dest / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )
    print("complete", n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "metrics", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
