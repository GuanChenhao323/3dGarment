"""Independently verify grouped rule generation, preserving the full cohort."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_ratio_groups import MODES
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RAW, RULES, evaluate
from grade_spatial_ratio import requests
from pool_gather_laws import links
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import reference
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

ALL = ("common", *MODES)
PAIRS = (
    ("learned", "common"),
    ("learned", "neighbor"),
    ("learned", "shuffle"),
    ("neighbor", "common"),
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


def audit(graph, errors, ops):
    slots = graph["slots"]
    expected = [t for t in ops if t[0] == "gather"]
    valid = {
        x["index"]: t[3] for x, t in zip(errors, expected, strict=True) if x["role"]
    }
    if len(slots) != len(set(slots)) or not set(valid) <= set(slots):
        raise ValueError("Slot mismatch")
    target = {
        tuple(sorted((i, j))) for i, j in combinations(valid, 2) if valid[i] == valid[j]
    }
    out = {}
    for m, parts in graph["groups"].items():
        if sorted(j for g in parts for j in g) != list(range(len(slots))):
            raise ValueError("Partition")
        pairs = {tuple(sorted((slots[i], slots[j]))) for i, j in links(parts)}
        known = {p for p in pairs if all(j in valid for j in p)}
        out[m] = {
            "slots": len(slots),
            "confirmed": len(valid),
            "proposed": len(pairs),
            "known": len(known),
            "equal": len(known & target),
            "different": len(known - target),
            "unknown": len(pairs - known),
            "target": len(target),
        }
    return out


def grade_one(task):
    f, meta, ref, b, v, old, a, last = task
    if not f.exists():
        target = contour_key(*structure(json.loads(ref["geometry_text"])))
        truth = reference(ref)
        scores = {"common": last["scores"]["common"]}
        proof = {}
        z = b["drafts"]["late"]["drawing"]
        plans = {"late": b["rules"], "common": a["plans"]["common"], **v["plans"]}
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
        if any(
            any(x[k] != y[k] for k in ("index", "side", "role", "subset"))
            or (x["role"] and x["common"] != y["common"])
            for x, y in zip(errors, last["requests"], strict=True)
        ):
            raise ValueError("Different matches")
        graph = audit(
            v["graph"],
            errors,
            old["proof"]["late"]["initial"]["ops"] if z["status"] == "ok" else [],
        )
        for m in MODES:
            d = v["drawings"][m]
            p = v["steps"][m]
            if plans[m] == plans["common"]:
                if d != a["drawings"]["common"] or p != a["steps"]["common"]:
                    raise ValueError("Changed baseline")
                scores[m] = scores["common"]
                proof[m] = {"reuse": "common"}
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
        record_json(
            f,
            {
                **meta,
                "scores": scores,
                "proof": proof,
                "requests": errors,
                "graph": graph,
            },
        )
    row = read(f)
    if any(row[k] != v for k, v in meta.items()) or set(row["scores"]) != set(ALL):
        raise ValueError("Changed score")
    del row["proof"]
    return row, f.name, digest(f)


def summarize(rows):
    table, tests, family, audit = [], [], [], []
    graph = []
    for tag, g in groups(rows):
        for m in MODES:
            graph.append(
                {
                    "support": tag,
                    "n": len(g),
                    "method": m,
                    **{k: sum(x["graph"][m][k] for x in g) for k in g[0]["graph"][m]},
                }
            )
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
        "graph.csv": graph,
        "summary.csv": table,
        "pairs.csv": tests,
        "family.csv": family,
    }


def run(paired, refs, draw, grade, prior, previous, pred, out, first, workers):
    part = "first" if first else "all"
    dm, df = inputs(draw, "all", "draw_panel_vectors")
    gm, gf = inputs(grade, "all", "grade_panel_vectors")
    _om, of = inputs(prior, "all", "draw_spatial_ratio")
    vm, vf = inputs(previous, "all", "grade_spatial_ratio")
    pm, pf = inputs(pred, part, "draw_ratio_groups")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or pm["small"]
        or pm["old"] != digest(prior / "all/done.json")
        or vm["pred"] != digest(prior / "protocol.json")
        or vm["prior"] != digest(grade / "all/done.json")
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
                **vm["helpers"],
                **pm["helpers"],
                **signature(
                    (
                        "grade_spatial_ratio",
                        "draw_ratio_groups",
                        "draw_spatial_ratio",
                        "compare_visible_repairs",
                        "grade_panel_vectors",
                    )
                ),
            },
            "refs": digest(refs),
            "pred": digest(pred / "protocol.json"),
            "prior": digest(previous / "all/done.json"),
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
        b, v, old, a, last = [
            checked(d, h, i)
            for d, h in (
                (draw, df),
                (pred, pf),
                (grade, gf),
                (prior, of),
                (previous, vf),
            )
        ]
        if (
            last["base"] != gf[f.name]
            or last["input"] != of[f.name]
            or v["old"] != of[f.name]
            or a["input"] != df[f.name]
        ):
            raise ValueError("Prior mismatch")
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
        tasks.append((f, meta, ref, b, v, old, a, last))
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
    for k in ("paired", "refs", "draw", "grade", "prior", "previous", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    run(**vars(ap.parse_args()))
