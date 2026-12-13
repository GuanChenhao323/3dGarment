"""Independently verify spatial rule generation, preserving the full cohort."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_spatial_ratio import MODES
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RAW, RULES, evaluate
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import reference
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

ALL = ("late", *MODES)
PAIRS = (
    ("local", "common"),
    ("local", "shift"),
    ("local", "modal"),
    ("local", "late"),
    ("common", "late"),
)
COMPARE = (
    "verified",
    "t2",
    "exact_verified",
    "complete",
    "over",
    "fixed",
    "harmed",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
    "raw_over",
    "raw_complete",
    "raw_iou_ppm",
    "raw_f1_ppm",
)


def requests(g, plans, truth, before):
    # Freeze Late matches and raw donor length across all variants.
    addresses = {pair(*t[:2]): j for j, t in enumerate(g["stitches"])}
    if len(addresses) != len(before) or len(addresses) != len(g["stitches"]):
        raise ValueError("Addresses")
    result = []
    for t in truth:
        if t[0] != "gather":
            continue
        j = addresses[pair(*t[1:3])]
        side = [tuple(a) for a in g["stitches"][j][:2]].index(tuple(t[1]))
        pred = plans["late"][j]
        role = int(bool(pred and pred[1] == side))
        row = {
            "index": j,
            "side": side,
            "role": role,
            "subset": "modal" if round(t[3], 5) == 1.10 else "other",
        }
        if role:
            for m, p in plans.items():
                x = p[j]
                if not x or x[1] != side:
                    raise ValueError("Changed donor")
                err = before[j][side] * abs(1 / t[3] - 1 / x[2])
                row[m] = {"error_um": round(1000 * err), "hit": int(err <= 3.0)}
        result.append(row)
    return result


def grade_one(task):
    f, meta, ref, b, v, old = task
    if not f.exists():
        target = contour_key(*structure(json.loads(ref["geometry_text"])))
        truth = reference(ref)
        scores = {"late": old["scores"]["late"]}
        proof = {}
        z = b["drafts"]["late"]["drawing"]
        plans = {"late": b["rules"], **v["plans"]}
        if z["status"] == "ok":
            exact = int(contour_key(*structure(z["geometry"])) == target)
            errors = requests(
                z["geometry"],
                plans,
                old["proof"]["late"]["initial"]["ops"],
                b["drafts"]["free"]["before"],
            )
        else:
            exact, errors = 0, []
        for m in MODES:
            d = v["drawings"][m]
            p = v["steps"][m]
            if plans[m] == plans["late"]:
                if d != z or p != b["solutions"]["late"]["independent"]:
                    raise ValueError("Changed baseline")
                scores[m] = scores["late"]
                proof[m] = {"reuse": "late"}
                continue
            result, trace = evaluate(
                ref,
                target,
                truth,
                {"drawing": d, "solutions": {k: p for k in RULES}},
                exact,
            )
            scores[m] = {
                **result["measured"],
                **{"raw_" + k: result["raw"][k] for k in RAW},
            }
            proof[m] = {"initial": trace["initial"], "final": trace["measured"]}
        record_json(f, {**meta, "scores": scores, "proof": proof, "requests": errors})
    row = read(f)
    if any(row[k] != v for k, v in meta.items()) or set(row["scores"]) != set(ALL):
        raise ValueError("Changed score")
    del row["proof"]
    return row, f.name, digest(f)


def summarize(rows):
    table, tests, family, audit = [], [], [], []
    for tag, g in groups(rows):
        for s in ("modal", "other"):
            r = [x for row in g for x in row["requests"] if x["subset"] == s]
            ok = [x for x in r if x["role"]]
            for m in ALL:
                audit.append(
                    {
                        "support": tag,
                        "n": len(g),
                        "method": m,
                        "subset": s,
                        "gathers": len(r),
                        "correct": len(ok),
                        "hits": sum(x[m]["hit"] for x in ok),
                        "error_um": sum(x[m]["error_um"] for x in ok),
                    }
                )
        for m in ALL:
            v = [r["scores"][m] for r in g]
            raw = aggregate([{k: t["raw_" + k] for k in RAW} for t in v], RAW)
            table.append(
                {
                    "support": tag,
                    "n": len(g),
                    "method": m,
                    **{"raw_" + k: u for k, u in raw.items()},
                    **aggregate(v, FIELDS),
                }
            )
            for s in sorted({r["population"] for r in g}):
                subset = [r["scores"][m] for r in g if r["population"] == s]
                family.append(
                    {
                        "support": tag,
                        "n": len(g),
                        "method": m,
                        "subset": s,
                        "cases": len(subset),
                        **{
                            k: sum(t[k] for t in subset)
                            for k in (
                                "valid",
                                "complete",
                                "raw_over",
                                "verified",
                                "exact_verified",
                                "t2",
                                "matched",
                                "over",
                                "fixed",
                                "harmed",
                            )
                        },
                    }
                )
        for m, b in PAIRS:
            diff = np.array(
                [[r["scores"][m][k] - r["scores"][b][k] for k in COMPARE] for r in g],
                float,
            )
            for j, k in enumerate(COMPARE):
                if k.endswith("_ppm"):
                    diff[:, j] /= 1e6
            for k, z, ci in zip(COMPARE, diff.T, interval(diff), strict=True):
                tests.append(effect(tag, m, b, k, z, ci))
    return {
        "requests.csv": audit,
        "summary.csv": table,
        "pairs.csv": tests,
        "family.csv": family,
    }


def run(paired, refs, draw, grade, pred, out, first, workers):
    part = "first" if first else "all"
    dm, df = inputs(draw, "all", "draw_panel_vectors")
    gm, gf = inputs(grade, "all", "grade_panel_vectors")
    pm, pf = inputs(pred, part, "draw_spatial_ratio")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or pm["small"]
        or pm["draw"] != digest(draw / "all/done.json")
        or gm["pred"] != digest(draw / "protocol.json")
        or dm["paired"] != digest(paired / "paired.json")
        or gm["refs"] != digest(refs)
    ):
        raise ValueError("Incompatible archive")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **gm["helpers"],
                **pm["helpers"],
                **signature(
                    (
                        "draw_spatial_ratio",
                        "compare_visible_repairs",
                        "grade_panel_vectors",
                    )
                ),
            },
            "refs": digest(refs),
            "pred": digest(pred / "protocol.json"),
            "prior": digest(grade / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {"source": stamp, "input": digest(pred / part / "done.json")},
    )
    tasks = []
    n = 8 if first else 500
    for i, ref in enumerate(cohort(paired, refs)[:n], 1):
        f = out / f"case_{i:03d}.json"
        b, v, old = [checked(d, h, i) for d, h in ((draw, df), (pred, pf), (grade, gf))]
        if v["input"] != df[f.name] or old["input"] != df[f.name]:
            raise ValueError("Unpaired")
        meta = {
            "rank": i,
            "source": stamp,
            "input": pf[f.name],
            "base": gf[f.name],
            "unseen": old["unseen"],
            "population": old["population"],
        }
        tasks.append((f, meta, ref, b, v, old))
    rows = []
    files = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row, k, v in pool.map(grade_one, tasks):
            rows.append(row)
            files[k] = v
            if len(files) % 25 == 0:
                print(len(files), flush=True)
    if len(files) != n:
        raise ValueError("Missing rows")
    finish(out, part, files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "grade", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    run(**vars(ap.parse_args()))
