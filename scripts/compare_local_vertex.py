"""Post hoc same-width control for the impact of opposite geometry after projection."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_vertex_topology import cluster
from free_boundary_lengths import restore
from grade_joint_runs import assess_new
from grade_stitch_vertex import BASE, RULES, sealed
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import parse_output
from score_stitch_vertex import compare
from seam_fragments import signature
from solve_joint_runs import solve
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

METRICS = (
    "verified",
    "exact_verified",
    "shared_over",
    "over",
    "cut_directed",
    "t1_fail",
)


def summarize(rows):
    table = []
    paired = []
    clusters = []
    for tag, g in groups(rows):
        for k in RULES:
            for m in ("local", "paired"):
                counts = {v: sum(r[m][k][v] for r in g) for v in BASE}
                if counts["valid"] != len(g):
                    raise ValueError("Expected all draws and solves to pass")
                table.append(
                    {"support": tag, "n": len(g), "drawing": m, "rule": k, **counts}
                )
            delta = np.array(
                [[r["paired"][k][v] - r["local"][k][v] for v in METRICS] for r in g]
            )
            for key, z, ci in zip(METRICS, delta.T, interval(delta), strict=True):
                paired.append({"rule": k, **effect(tag, "paired", "local", key, z, ci)})
            for kind in ("exact", "collapsed"):
                for key in METRICS[:2]:
                    clusters.append(
                        {
                            "support": tag,
                            "n": len(g),
                            "kind": kind,
                            "rule": k,
                            "metric": key,
                            **cluster(g, kind, "paired", k, "local", k, key),
                        }
                    )
    return table, paired, clusters


def local_paths(d):
    if (
        d["local"]["status"] != "ok"
        or d["local"]["geometry"]["stitches"] != d["paired"]["geometry"]["stitches"]
    ):
        raise ValueError("Changed generated pairs")
    return solve(d["local"]["geometry"], d["rules"])


def evaluate(ref, d, raw, old, paths):
    target = structure(json.loads(ref["geometry_text"]))
    obj = d["local"]["geometry"]
    exact = int(contour_key(*structure(obj)) == contour_key(*target))
    record = assess_new(ref, d["local"], paths, exact, False, None)
    tr = record["trace"]
    source = raw["trace"]["local"]
    if (
        compact(tr["oracle"]) != compact(source["ops"])
        or tr["before"] != source["bad"]
        or tr["correspondence"] != source["correspondence"]
    ):
        raise ValueError("Changed local grading")
    anchor = raw["trace"]["prefix"]["ops"]
    p = parse_output(compact(obj), "geometry")[0]
    for k in RULES:
        v = record["results"][k]
        if (
            not v["valid"]
            or v["matched"] != raw["local"]["matched"]
            or v["over"] != raw["local"]["over"] - v["fixed"] + v["harmed"]
        ):
            raise ValueError("Unexpected solver failure or changed seams")
        q = restore(p, **paths[k]["step"])
        n = len(compare(q, anchor))
        v.update(shared_over=n, shared_pass=len(anchor) - n)
        if v["verified"] > v["cut_directed"] or old["paired"][k]["shared_over"] + old[
            "paired"
        ][k]["shared_pass"] != len(anchor):
            raise ValueError("Changed endpoint")
    return {
        "rank": d["rank"],
        "unseen": old["unseen"],
        "paired": old["paired"],
        "local": record["results"],
        "proof": record["proof"],
    }


def run(pred, out, first, score):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    n = 8 if first else 500
    meta = read(pred / "protocol.json")
    dp = sealed(pred, part)
    if (
        meta["code"] != digest(Path(__file__).with_name("predict_stitch_vertex.py"))
        or meta["helpers"] != signature(meta["helpers"])
        or meta["small"]
        or len(dp) != n
    ):
        raise ValueError("Wrong generator")
    protocol = {
        "code": digest(Path(__file__)),
        "pred": digest(pred / "protocol.json"),
        "helpers": signature(
            (
                "grade_stitch_vertex",
                "grade_joint_runs",
                "solve_joint_runs",
                "free_boundary_lengths",
                "run_free_boundary",
                "bounded_gathers",
                "metric_policy_factorial",
                "audit_vertex_topology",
                "audit_cross_topology",
                "audit_bounded_gathers",
                "score_stitch_vertex",
                "solve_stitch_vertex",
            )
        ),
    }
    if score:
        paired, refs, raw, gate = score
        ds = sealed(out / "solve", part)
        dr = sealed(raw, part)
        dg = sealed(gate, part)
        cfg = read(gate / "protocol.json")
        if (
            read(out / "solve/protocol.json") != protocol
            or cfg["full"]
            or cfg["raw"] != digest(raw / "protocol.json")
            or cfg["helpers"] != signature(cfg["helpers"])
            or cfg["code"] != digest(Path(__file__).with_name("grade_stitch_vertex.py"))
            or read(raw / "protocol.json")["refs"] != digest(refs)
            or meta["paired"] != digest(paired / "paired.json")
        ):
            raise ValueError("Wrong reference inputs")
        protocol.update(gate=digest(gate / "protocol.json"))
        cases = cohort(paired, refs)
    root = out / ("score" if score else "solve")
    root.mkdir(parents=True, exist_ok=True)
    record_json(root / "protocol.json", protocol)
    stamp = digest(root / "protocol.json")
    rows = []
    files = {}
    for i in range(1, n + 1):
        name = f"case_{i:03d}.json"
        d = read(pred / name)
        if (
            d["rank"] != i
            or d["source"] != protocol["pred"]
            or dp[name] != digest(pred / name)
        ):
            raise ValueError("Unsealed prediction")
        origin = {"source": stamp, "prediction": dp[name]}
        if score:
            if (
                dr[name] != digest(raw / name)
                or ds[name] != digest(out / "solve" / name)
                or dg[name] != digest(gate / name)
            ):
                raise ValueError("Unsealed control")
            old = read(gate / name)
            draw = read(raw / name)
            proposal = read(out / "solve" / name)
            if (
                old["raw"] != dr[name]
                or not old["rank"] == draw["rank"] == proposal["rank"] == i
                or not proposal["prediction"] == draw["prediction"] == dp[name]
                or old["unseen"] != draw["unseen"]
            ):
                raise ValueError("Wrong control")
            origin.update(gate=dg[name], solution=ds[name])
        path = root / name
        if not path.exists():
            data = (
                evaluate(cases[i - 1], d, draw, old, proposal["paths"])
                if score
                else {"rank": i, "paths": local_paths(d)}
            )
            record_json(path, json.loads(compact({**origin, **data})))
        row = read(path)
        if row["rank"] != i or any(row[k] != v for k, v in origin.items()):
            raise ValueError("Stale result")
        files[name] = digest(path)
        if score:
            target = structure(json.loads(cases[i - 1]["geometry_text"]))
            rows.append(
                {
                    **row,
                    "exact": contour_key(*target),
                    "collapsed": contour_key(*target, True),
                }
            )
        if i % 50 == 0:
            print(root.name, i, flush=True)
    folder = root / part
    folder.mkdir(exist_ok=True)
    if score:
        for k, table in zip(
            ("summary", "paired", "topology"), summarize(rows), strict=True
        ):
            dest = folder / (k + ".csv")
            write(dest, table)
            files[part + "/" + dest.name] = digest(dest)
    record_json(folder / "done.json", {"source": stamp, "files": files})
    print("complete", root.name, n, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pred", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument(
        "--score", type=Path, nargs=4, metavar=("PAIRED", "REFS", "RAW", "GATE")
    )
    run(**vars(ap.parse_args()))
