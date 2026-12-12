"""Seal bounded image-only predictions with a common equality policy for ease."""

import argparse
import json
from collections import Counter
from pathlib import Path

from compare_visible_repairs import pair
from free_pair_readout import project
from metric_policy_factorial import restrict
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand

HEADS = ("program", "measured")


def compare(a, b):
    if len(a) != len(b):
        raise ValueError("Different stitch counts")
    if a == b:
        return "same"
    if any(bool(x) != bool(y) for x, y in zip(a, b, strict=True)):
        return "location"
    if any(x and x[1] != y[1] for x, y in zip(a, b, strict=True)):
        return "direction"
    return "ratio"


def plan(obj, pred):
    codes = {m: restrict(pred[m]) for m in HEADS}
    kind = compare(*codes.values())
    fresh = {}
    reuse = {}
    for m, c in codes.items():
        ops = expand(obj, c)
        if not any(c):
            reuse[m] = "equal"
        elif c == pred[m]:
            reuse[m] = m
        else:
            fresh[m] = sorted(ops, key=lambda op: pair(*op[1:3]))
    return kind, reuse, fresh


def solve(i, d, r):
    if not i == d["rank"] == r["rank"] or d["status"] != r["status"]:
        raise ValueError("Unpaired predictions")
    row = {"rank": i, "kind": "generation_rejected", "reuse": {}, "paths": {}}
    if d["status"] != "ok":
        return row
    obj = d["geometry"]
    kind, reuse, ops = plan(obj, r)
    p = parse_output(compact(obj), "geometry")[0]
    row.update(kind=kind, reuse=reuse, paths=project(ops, p))
    return row


def run(pred, extra, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    meta = read(extra / "sealed.json")
    base = read(pred / "sealed.json")
    if (
        meta["source"] != digest(pred / "sealed.json")
        or meta["rules"] != digest(extra / "rules.json")
        or meta["code"] != digest(Path(__file__).with_name("predict_pair_readout.py"))
        or base["files"]["draw.json"] != digest(pred / "draw.json")
        or base["code"] != digest(Path(__file__).with_name("predict_serial_plain.py"))
    ):
        raise ValueError("Unsealed input")
    data = read(pred / "draw.json")
    rules = read(extra / "rules.json")
    if len(data) != 500 or len(rules) != 500:
        raise ValueError("Unexpected cohort")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(extra / "sealed.json"),
            "helpers": signature(
                (
                    "free_pair_readout",
                    "free_boundary_lengths",
                    "guard_cut_geometry",
                    "run_free_boundary",
                    "shared_lengths",
                    "metric_policy_factorial",
                    "score_stitch_program",
                )
            ),
            "expand": digest(Path("sewable/gen/stitch_program.py")),
            "geometry": digest(Path("sewable/core/geometry.py")),
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    counts = Counter()
    part = out / ("first" if first else "all")
    for i, (d, r) in enumerate(zip(data, rules, strict=True), 1):
        if first and i > 8:
            break
        path = out / f"case_{i:03d}.json"
        if not path.exists():
            row = solve(i, d, r)
            row["source"] = stamp
            record_json(path, json.loads(compact(row)))
        row = read(path)
        if row["source"] != stamp or row["rank"] != i:
            raise ValueError("Different solve")
        files[path.name] = digest(path)
        counts[row["kind"]] += 1
        if i % 50 == 0:
            print("solve", i, flush=True)
    part.mkdir(exist_ok=True)
    record_json(part / "done.json", {"source": stamp, "files": files, "counts": counts})
    print("sealed", len(files), dict(counts), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("pred", "extra", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
