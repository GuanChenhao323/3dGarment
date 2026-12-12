"""Materialize generated intrinsic lengths, using no validation relations for decoding."""

import argparse
import json
from pathlib import Path

import numpy as np
from guard_cut_geometry import failures
from metric_contour import ClosureError, feasible, metric, render, targets
from predict_stitch_program import digest, read, record_json
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact

ARMS = ("raw", "independent", "equal", "measured", "program")
COLS = (
    "generation_rejected",
    "polygon",
    "iteration",
    "zero_chord",
    "metric",
    "invalid",
    "valid",
    "panels",
    "unclosable_fixed",
    "unclosable",
    "over_10",
    "max_vertex_um",
    "t1_fail",
    "new_cut",
    "orientation",
    "cut_ok",
)


def area(v):
    x, y = np.asarray(v).T
    return x @ np.roll(y, -1) - y @ np.roll(x, -1)


def propose(obj, lengths, codes):
    v = dict.fromkeys(COLS, 0)
    v["panels"] = len(obj["panels"])
    try:
        target = targets(obj, lengths, codes)
        for p in obj["panels"]:
            _, d, active = metric(p, target)
            if not feasible(d):
                v["unclosable_fixed"] += 1
                v["unclosable"] += int(active.all())
        if v["unclosable"]:
            raise ClosureError("polygon")
        g, motion = render(obj, target)
    except ClosureError as exc:
        v[str(exc)] = 1
        return v, None
    v["max_vertex_um"] = round(1000 * motion)
    v["over_10"] = int(motion > 10.00001)
    v["orientation"] = int(
        any(
            area(p["verts"]) * area(q["verts"]) <= 0
            for p, q in zip(obj["panels"], g["panels"], strict=True)
        )
    )
    return v, g


def decode(i, base, pred):
    if base["rank"] != i or pred["rank"] != i or pred["status"] != base["status"]:
        raise ValueError("Wrong source")
    row = {"rank": i, "drawings": {}}
    if pred["status"] != "ok":
        for m in ARMS:
            row[m] = {**dict.fromkeys(COLS, 0), "generation_rejected": 1}
        return row
    g = base["geometry"]
    old = parse_output(compact(g), "geometry")[0]
    before = failures(old)
    codes = {
        "independent": None,
        "equal": [0] * len(g["stitches"]),
        "program": pred["program"],
        "measured": pred["measured"],
    }
    cache = {}
    for m in ARMS:
        if m == "raw":
            v = dict.fromkeys(COLS, 0)
            v["panels"] = len(g["panels"])
            q = g
        else:
            key = compact(codes[m])
            if key not in cache:
                cache[key] = propose(g, pred["lengths"], codes[m])
            stats, q = cache[key]
            v = dict(stats)
        if q is not None:
            if q["stitches"] != g["stitches"]:
                raise ValueError("Changed topology")
            try:
                p = parse_output(compact(q), "geometry")[0]
            except ERRORS:
                v["invalid"] = 1
            else:
                issues = failures(p)
                v.update(
                    valid=1,
                    t1_fail=int(bool(issues)),
                    new_cut=int(bool(issues - before)),
                    cut_ok=int(not issues),
                )
                row["drawings"][m] = q
        row[m] = v
    return row


def summarize(rows):
    table = []
    for m in ARMS:
        if any(sum(r[m][k] for k in COLS[:7]) != 1 for r in rows):
            raise ValueError("Missing outcome")
        v = {k: sum(r[m][k] for r in rows) for k in COLS}
        valid = [r[m]["max_vertex_um"] for r in rows if r[m]["valid"]]
        v["max_vertex_um"] = max(valid, default=0)
        v["median_vertex_um"] = round(np.median(valid)) if valid else ""
        table.append(dict(arm=m, n=len(rows), **v))
    return table


def run(pred, metrics, out, first, given=None):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    mode = "given" if given else "free"
    src = metrics / mode
    cfg = read(src / "sealed.json")
    if (
        cfg["mode"] != mode
        or cfg["n"] != 500
        or cfg["code"] != digest(Path(__file__).with_name("predict_metric_edges.py"))
        or cfg["helpers"] != signature(cfg["helpers"])
        or cfg["data"] != digest(src / "lengths.json")
        or cfg["pred"] != digest(pred / "sealed.json")
        or read(pred / "sealed.json")["files"]["draw.json"]
        != digest(pred / "draw.json")
    ):
        raise ValueError("Changed prediction")
    n = 8 if first else 500
    part = "first" if first else "all"
    if given:
        if cfg["given"] != digest(given / "all/done.json"):
            raise ValueError("Changed diagnostic")
        lock = read(given / "all/done.json")
        if not (out / "free" / part / "done.json").exists():
            raise ValueError("Complete independent run first")
    else:
        drawings = read(pred / "draw.json")
        if len(drawings) != 500:
            raise ValueError("Lost drawings")
    rows = read(src / "lengths.json")
    if len(rows) != 500:
        raise ValueError("Missing metrics")
    folder = out / mode
    folder.mkdir(parents=True, exist_ok=True)
    record_json(
        folder / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(src / "sealed.json"),
            "helpers": signature(
                (
                    "metric_contour",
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
    records = []
    for i, r in enumerate(rows[:n], 1):
        name = f"case_{i:03d}.json"
        if given:
            if lock["files"][name] != digest(given / name):
                raise ValueError("Wrong given case")
            prev = read(given / name)
            base = {
                "rank": prev["rank"],
                "status": "ok",
                "geometry": prev["drawings"]["plain"],
            }
        else:
            base = drawings[i - 1]
        path = folder / name
        if not path.exists():
            item = decode(i, base, r)
            record_json(path, json.loads(compact(item)))
        item = read(path)
        if item["rank"] != i:
            raise ValueError("Wrong index")
        item.pop("drawings")
        records.append(item)
        files[name] = digest(path)
        if i % 25 == 0:
            print(mode, i, flush=True)
    dest = folder / part
    dest.mkdir(exist_ok=True)
    write(dest / "summary.csv", summarize(records))
    record_json(
        dest / "done.json", {"source": digest(folder / "protocol.json"), "files": files}
    )
    print("complete", mode, n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "metrics", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--given", type=Path)
    run(**vars(p.parse_args()))
