"""Hold the gather magnitude fixed while keeping predicted incidence and direction."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from bounded_gathers import HEADS
from compare_visible_repairs import pair
from free_pair_readout import project
from metric_policy_factorial import restrict
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand


def mode(labels):
    gathers = labels[labels[:, 0] >= 3, 1]
    stats = Counter(np.round(np.exp(gathers.astype(float)), 5))
    (value, count), second = stats.most_common(2)
    if value != 1.1 or count <= second[1]:
        raise ValueError("Changed training mode")
    return float(value), int(count), len(gathers)


def fixed(codes, value):
    return [[c[0], c[1], value] if c else 0 for c in restrict(codes)]


def solve(d, r, value):
    if d["rank"] != r["rank"] or d["status"] != r["status"]:
        raise ValueError("Mismatched inputs")
    row = {"rank": d["rank"], "paths": {}, "status": d["status"]}
    if d["status"] != "ok":
        return row
    g = d["geometry"]
    p = parse_output(compact(g), "geometry")[0]
    plans = {}
    for m in HEADS:
        codes = fixed(r[m], value)
        ops = sorted(expand(g, codes), key=lambda t: pair(*t[1:3]))
        if any(codes):
            plans[m] = ops
    row["paths"] = project(plans, p)
    return row


def run(data, pred, rules, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    meta = read(data / "protocol.json")
    baseline = read(pred / "sealed.json")
    extra = read(rules / "sealed.json")
    if (
        meta["pilot"]
        or meta["files"]["program.npy"] != digest(data / "program.npy")
        or meta["paired"] != baseline["paired"]
        or baseline["files"]["draw.json"] != digest(pred / "draw.json")
        or extra["source"] != digest(pred / "sealed.json")
        or extra["rules"] != digest(rules / "rules.json")
    ):
        raise ValueError("Different cohort")
    val, count, n = mode(np.load(data / "program.npy", allow_pickle=False))
    ds = read(pred / "draw.json")
    rs = read(rules / "rules.json")
    if len(ds) != 500 or len(rs) != 500:
        raise ValueError("Missing drawings")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(rules / "sealed.json"),
            "data": digest(data / "protocol.json"),
            "value": val,
            "count": count,
            "n": n,
            "helpers": signature(
                (
                    "bounded_gathers",
                    "metric_policy_factorial",
                    "free_pair_readout",
                    "run_free_boundary",
                    "free_boundary_lengths",
                    "shared_lengths",
                    "guard_cut_geometry",
                    "score_stitch_program",
                )
            ),
        },
    )
    files = {}
    stamp = digest(out / "protocol.json")
    for i in range(8 if first else len(ds)):
        path = out / f"case_{i+1:03d}.json"
        if not path.exists():
            row = solve(ds[i], rs[i], val)
            record_json(path, json.loads(compact(dict(**row, source=stamp))))
        row = read(path)
        if row["source"] != stamp or row["rank"] != i + 1:
            raise ValueError("Changed output")
        files[path.name] = digest(path)
        if (i + 1) % 100 == 0:
            print("solved", i + 1, flush=True)
    record_json(
        out / ("first.json" if first else "done.json"),
        {"source": stamp, "files": files},
    )
    print("complete", len(files), val, count, n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "pred", "rules", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
