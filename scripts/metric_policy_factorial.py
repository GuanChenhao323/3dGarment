"""Complete a 2 by 3 design without giving the measured head a different ease policy."""

import argparse
import json
from pathlib import Path

import numpy as np
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from run_adjust_metric import FIELDS, generate
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact, expand

MODES = ("equal", "measured", "program", "equal_raw", "geometry_raw", "program_raw")


def restrict(codes):
    return [x if x != 0 and x[0] == "gather" else 0 for x in codes]


def proposals(r):
    a = restrict(r["program"])
    b = restrict(r["measured"])
    if len(a) != len(b) or len(a) != len(r["lengths"]):
        raise ValueError("Different pair counts")
    equal = [0] * len(a)
    return {
        "equal": equal,
        "measured": b,
        "program": a,
        "equal_raw": equal,
        "geometry_raw": b,
        "program_raw": a,
    }


def decode(i, d, r, old):
    if not i == r["rank"] == d["rank"] == old["rank"] or r["status"] != d["status"]:
        raise ValueError("Changed order")
    row = {"rank": i, "drawings": {}, "paths": {}, "reuse": {}}
    if r["status"] != "ok":
        for m in MODES:
            row[m] = {**dict.fromkeys(FIELDS, 0), "generation_rejected": 1}
        return row
    g = d["geometry"]
    p = parse_output(compact(g), "geometry")[0]
    initial = failures(p)
    raw = [[float(p.edge(tuple(k)).length()) for k in s[:2]] for s in g["stitches"]]
    codes = proposals(r)
    refs = {
        "equal": (False, codes["equal"]),
        "measured": (False, r["measured"]),
        "program": (False, r["program"]),
        "robust": (False, codes["program"]),
        "anchor": (True, r["program"]),
    }
    cache = {}
    for source, (direct, ops) in refs.items():
        key = (direct, compact(ops))
        if key in cache and cache[key][1] != old["drawings"].get(source):
            raise ValueError("Inconsistent cache")
        cache[key] = (
            old[source],
            old["drawings"].get(source),
            old["paths"][source],
            source,
        )
    for m in MODES:
        direct = m.endswith("_raw")
        key = (direct, compact(codes[m]))
        if key not in cache:
            v, q, proof = generate(
                g, raw if direct else r["lengths"], codes[m], initial
            )
            cache[key] = (v, q, proof, None)
        v, q, proof, source = cache[key]
        if source is not None:
            row["reuse"][m] = source
        row[m] = v
        row["paths"][m] = proof
        if q is not None:
            full = (
                r["program"]
                if m in ("program", "program_raw")
                else r["measured"] if m in ("measured", "geometry_raw") else codes[m]
            )
            check = parse_output(compact(q), "geometry")[0]
            if any(residual(check, t) > 1.0e-4 for t in expand(q, full)):
                raise ValueError("Violation of unmodified proposal")
            row["drawings"][m] = q
    return row


def summarize(rows):
    table = []
    for m in MODES:
        if any(sum(r[m][k] for k in FIELDS[:6]) != 1 for r in rows):
            raise ValueError("Missing output")
        v = {k: sum(r[m][k] for r in rows) for k in FIELDS}
        valid = [r[m]["motion_um"] for r in rows if r[m]["valid"]]
        v["motion_um"] = max(valid, default=0)
        v["median_vertex_um"] = round(np.median(valid)) if valid else ""
        table.append(
            dict(method=m, n=len(rows), reused=sum(m in r["reuse"] for r in rows), **v)
        )
    return table


def run(pred, metrics, archive, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    n = 8 if first else 500
    lock = read(archive / part / "done.json")
    cfg = read(archive / "protocol.json")
    meta = read(metrics / "sealed.json")
    if (
        cfg["source"] != digest(metrics / "sealed.json")
        or cfg["code"] != digest(Path(__file__).with_name("run_adjust_metric.py"))
        or cfg["helpers"] != signature(cfg["helpers"])
        or lock["source"] != digest(archive / "protocol.json")
        or meta["mode"] != "free"
        or meta["pred"] != digest(pred / "sealed.json")
        or meta["data"] != digest(metrics / "lengths.json")
        or read(pred / "sealed.json")["files"]["draw.json"]
        != digest(pred / "draw.json")
    ):
        raise ValueError("Changed inputs")
    src = read(pred / "draw.json")
    rules = read(metrics / "lengths.json")
    if len(src) != 500 or len(rules) != 500:
        raise ValueError("Incomplete inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "source": lock["source"],
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "run_adjust_metric",
                    "adjust_metric_edges",
                    "metric_contour",
                    "guard_cut_geometry",
                    "score_stitch_program",
                )
            ),
        },
    )
    files = {}
    rows = []
    for i in range(1, n + 1):
        name = f"case_{i:03d}.json"
        if digest(archive / name) != lock["files"][name]:
            raise ValueError("Changed original")
        path = out / name
        if not path.exists():
            result = decode(i, src[i - 1], rules[i - 1], read(archive / name))
            record_json(
                path, json.loads(compact(dict(**result, source=lock["files"][name])))
            )
        result = read(path)
        if result["rank"] != i or result["source"] != lock["files"][name]:
            raise ValueError("Changed replay")
        files[name] = digest(path)
        rows.append({k: result[k] for k in (*MODES, "reuse")})
        if i % 25 == 0:
            print("draw", i, flush=True)
    dest = out / part
    dest.mkdir(exist_ok=True)
    write(dest / "summary.csv", summarize(rows))
    record_json(
        dest / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )
    print("complete", n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "metrics", "archive", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
