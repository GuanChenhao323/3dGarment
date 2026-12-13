"""Score the scaled sensitivity arm, then join by sealed paths to the primary study."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from audit_direct_feasibility import solve
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_design_pool import COMPARE, item, perimeter
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RAW, RULES, evaluate
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

CONTROLS = ("worst", "design", "seam", "direct", "paired")


def grade_one(task):
    f, meta, ref, entry, exact = task
    if not f.exists():
        truth = reference(ref)
        target = contour_key(*structure(json.loads(ref["geometry_text"])))
        z = {
            "drawing": entry["drawing"],
            "solutions": dict.fromkeys(RULES, entry["solution"]),
        }
        stats, extra = evaluate(ref, target, truth, z, exact)
        bound = size = 0
        if stats["raw"]["valid"]:
            p = parse_output(compact(entry["drawing"]["geometry"]), "geometry")[0]
            size = perimeter(p)
            if stats["raw"]["complete"]:
                bound = solve(p, extra["initial"]["ops"])[0]["feasible"]
        s = item(
            stats["raw"], stats["measured"], bound, size, perimeter(truth[0]), exact
        )
        record_json(
            f,
            json.loads(
                compact(
                    {
                        **meta,
                        "scaled": s,
                        "proof": {
                            "before": extra["initial"],
                            "after": extra["measured"],
                        },
                    }
                )
            ),
        )
    row = read(f)
    if any(row[k] != v for k, v in meta.items()):
        raise ValueError("Stale case")
    return f.name, digest(f)


def summarize(rows):
    table = []
    pairs = []
    for tag, g in groups(rows):
        for key in ("all", *sorted({r["population"] for r in g})):
            subset = [r["scaled"] for r in g if key == "all" or r["population"] == key]
            raw = aggregate([{k: t["raw_" + k] for k in RAW} for t in subset], RAW)
            valid = raw["valid"]
            shape = {
                k: round(sum(t[k] for t in subset) / valid) if valid else 0
                for k in ("perim_ppm", "size_err_ppm")
            }
            table.append(
                {
                    "support": tag,
                    "n": len(g),
                    "subset": key,
                    "cases": len(subset),
                    "method": "scaled",
                    **{"raw_" + k: v for k, v in raw.items()},
                    **aggregate(subset, FIELDS),
                    "reference": sum(t["reference"] for t in subset),
                    **shape,
                }
            )
        for k in CONTROLS:
            diff = np.array(
                [[r["scaled"][j] - r["scores"][k][j] for j in COMPARE] for r in g],
                float,
            )
            for j, metric in enumerate(COMPARE):
                if metric.endswith("_ppm"):
                    diff[:, j] /= 1e6
            for metric, z, ci in zip(COMPARE, diff.T, interval(diff), strict=True):
                pairs.append(effect(tag, "scaled", k, metric, z, ci))
    return {"summary.csv": table, "pairs.csv": pairs}


def join(a, b):
    if (
        a["path"] != b["input"]
        or a["rank"] != b["rank"]
        or a["unseen"] != b["unseen"]
        or a["direct"] != b["direct"]
    ):
        raise ValueError("Wrong pair")
    return {
        "rank": a["rank"],
        "unseen": a["unseen"],
        "population": b["population"],
        "scores": b["scores"],
        "scaled": a["scaled"],
    }


def combine(out, main, part, n):
    sm, sf = inputs(out, part, "grade_scaled_worst")
    gm, gf = inputs(main, part, "grade_design_pool")
    if (
        sm["main"] != digest(main / "protocol.json")
        or gm["refs"] != sm["refs"]
        or sm["checks"] != gm["checks"]
    ):
        raise ValueError("Changed check")
    rows = [join(checked(out, sf, i), checked(main, gf, i)) for i in range(1, n + 1)]
    dst = out / (part + "_comparison")
    dst.mkdir(exist_ok=True)
    files = {}
    for k, t in summarize(rows).items():
        write(dst / k, t)
        files[k] = digest(dst / k)
    record_json(
        dst / "done.json",
        {
            "main": digest(main / part / "done.json"),
            "scaled": digest(out / part / "done.json"),
            "files": files,
        },
    )
    print("compared", n, flush=True)


def run(paired, refs, earlier, replay, draw, main, pred, out, first, workers, collect):
    part = "first" if first else "all"
    n = 8 if first else 500
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    if collect:
        return combine(out, main, part, n)
    m = read(main / "protocol.json")
    dm, df = inputs(draw, "all", "draw_design_pool")
    pm, pf = inputs(pred, part, "draw_scaled_worst")
    gm, gf = inputs(earlier, "all", "verify_part_aux")
    rm, rf = inputs(replay, "all", "replay_part_plain")
    checks = {
        k: digest(Path("sewable/eval") / k) for k in ("metrics.py", "sewability.py")
    }
    if (
        dm["small"]
        or dm["paired"] != digest(paired / "paired.json")
        or pm["draw"] != digest(draw / "all/done.json")
        or m["pred"] != digest(draw / "protocol.json")
        or not m["refs"] == gm["refs"] == rm["refs"] == digest(refs)
        or m["reference"] != digest(replay / "all/done.json")
        or m["checks"] != checks
    ):
        raise ValueError("Changed scoring")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **m["helpers"],
                **pm["helpers"],
                **signature(("grade_design_pool", "draw_scaled_worst")),
            },
            "checks": checks,
            "main": digest(main / "protocol.json"),
            "refs": digest(refs),
            "pred": digest(pred / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    tasks = []
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        f = out / f"case_{i:03d}.json"
        d, g, r, z = [
            checked(t, h, i)
            for t, h in ((draw, df), (earlier, gf), (replay, rf), (pred, pf))
        ]
        if (
            z["input"] != df[f.name]
            or d["draw"] != g["input"]
            or r["input"] != gf[f.name]
        ):
            raise ValueError("Different baseline")
        meta = {
            "source": stamp,
            "rank": i,
            "unseen": g["unseen"],
            "input": pf[f.name],
            "path": df[f.name],
            "direct": rf[f.name],
        }
        tasks.append((f, meta, ref, z, g["exact"]["sum"]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        files = dict(pool.map(grade_one, tasks))
    if len(files) != n:
        raise ValueError("Lost rows")
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "earlier", "replay", "draw", "main", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    run(**vars(ap.parse_args()))
