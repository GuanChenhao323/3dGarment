"""Reproject freely generated drawings without opening the reference manifest or scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import scipy
from compare_visible_repairs import pair
from free_pair_readout import project
from metric_policy_factorial import restrict
from predict_stitch_program import digest, read, record_json
from protected_projection import refine
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand

ARMS = ("equal_count", "median_count", "posterior")


def plans(g, codes, choices, grid):
    selection = restrict(codes)
    if [j for j, t in enumerate(selection) if t] != [c["index"] for c in choices]:
        raise ValueError("Missing gather")
    weights = {}
    for c in choices:
        j = c["index"]
        prob = np.array(c["prob"])
        if (
            len(prob) != len(grid)
            or abs(prob.sum() - 1) > 1e-6
            or np.any(prob < 0)
            or not np.isfinite(prob).all()
        ):
            raise ValueError("Malformed distribution")
        k = int(np.searchsorted(prob.cumsum(), 0.5))
        if k != c["ids"][0]:
            raise ValueError("Changed median")
        selection[j] = [*selection[j][:2], grid[k]]
        weights[j] = prob
    ops = expand(g, selection)
    order = sorted(range(len(ops)), key=lambda i: pair(*ops[i][1:3]))
    probs = {i: weights[j] for i, j in enumerate(order) if j in weights}
    return [ops[j] for j in order], probs


def solve(d, r, draw, grid):
    if (
        d["rank"] != r["rank"]
        or d["rank"] != draw["rank"]
        or not d["status"] == draw["status"] == r["status"]
    ):
        raise ValueError("Unpaired input")
    out = {"rank": d["rank"], "status": d["status"], "paths": {}}
    if d["status"] != "ok":
        return out
    g = d["geometry"]
    p = parse_output(compact(g), "geometry")[0]
    equal = [["seam_equal", *k] for k in sorted(pair(s.a, s.b) for s in p.stitches)]
    baseline = project({"equal": equal}, p)["equal"]
    out["equal_step"] = baseline["step"]
    paths = out["paths"]
    paths["equal_count"] = refine(p, equal, baseline, {}, grid, False)
    if not draw["choices"]:
        if any(restrict(r["program"])) or draw["paths"]:
            raise ValueError("Different control")
        for k in ARMS[1:]:
            paths[k] = paths["equal_count"]
    else:
        median, weights = plans(g, r["program"], draw["choices"], grid)
        if [pair(*x[1:3]) for x in median] != [pair(*x[1:3]) for x in equal]:
            raise ValueError("Changed pairing")
        for k in ARMS[1:]:
            paths[k] = refine(
                p, median, draw["paths"]["median"], weights, grid, k == "posterior"
            )
    return out


def run(pred, rules, draw, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    src = read(draw / "protocol.json")
    lock = read(draw / "done.json")
    rs = read(rules / "sealed.json")
    if (
        lock["source"] != digest(draw / "protocol.json")
        or src["pilot"]
        or src["helpers"] != signature(src["helpers"])
        or src["source"] != digest(rules / "sealed.json")
        or rs["source"] != digest(pred / "sealed.json")
        or rs["rules"] != digest(rules / "rules.json")
        or read(pred / "sealed.json")["files"]["draw.json"]
        != digest(pred / "draw.json")
        or src["code"]
        != digest(Path(__file__).with_name("predict_gather_distribution.py"))
    ):
        raise ValueError("Changed model outputs")
    ds = read(pred / "draw.json")
    given = read(rules / "rules.json")
    if not len(ds) == len(given) == len(lock["files"]) == 500:
        raise ValueError("Changed cohort")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "scipy": scipy.__version__,
            "source": digest(draw / "done.json"),
            "helpers": signature(
                (
                    "protected_projection",
                    "free_boundary_lengths",
                    "free_pair_readout",
                    "run_free_boundary",
                    "minimum_seam_radius",
                    "shared_lengths",
                    "guard_cut_geometry",
                    "metric_policy_factorial",
                    "score_stitch_program",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    counts = dict.fromkeys(ARMS, 0)
    for i in range(8 if first else 500):
        name = f"case_{i+1:03d}.json"
        path = out / name
        source = digest(draw / name)
        if source != lock["files"][name] or ds[i]["rank"] != i + 1:
            raise ValueError("Changed order")
        if not path.exists():
            row = solve(ds[i], given[i], read(draw / name), src["grid"])
            record_json(
                path, json.loads(compact(dict(**row, source=source, stamp=stamp)))
            )
        row = read(path)
        if row["source"] != source or row["stamp"] != stamp or row["rank"] != i + 1:
            raise ValueError("Wrong output")
        for k, v in row["paths"].items():
            counts[k] += int(v["step"] is not None)
        files[name] = digest(path)
        if (i + 1) % 25 == 0:
            print(i + 1, counts, flush=True)
    record_json(
        out / ("first.json" if first else "done.json"),
        {"source": stamp, "files": files, "counts": counts},
    )
    print("complete", len(files), counts, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "rules", "draw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
