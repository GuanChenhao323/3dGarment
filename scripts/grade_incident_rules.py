"""Check predicted instructions by independent reference transfer and rematching."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from audit_instruction_conflicts import jointly_possible, kind
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_design_pool import prior_entry
from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RAW, RULES, check, evaluate
from minimum_seam_radius import individual
from predict_inverse_gather import prior
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval
from train_incident_rules import ARMS

from sewable.gen.stitch_program import compact, expand

ALL = ("direct", *ARMS)
PAIRS = (
    ("adjacent", "local"),
    ("adjacent", "permuted"),
    ("adjacent", "direct"),
    ("local", "direct"),
    ("permuted", "local"),
)
LOCAL = (
    "targets",
    "proposed",
    "right",
    "missed",
    "extra",
    "reversed",
    "possible",
    "conflict",
    "role_block",
    "amount_block",
)
COMPARE = (
    "verified",
    "t2",
    "exact_verified",
    "iou_ppm",
    "f1_ppm",
    "t1_fail",
    "over",
    "fixed",
    "harmed",
    *LOCAL,
)


def local_counts(truth, pred, boxes):
    count = dict.fromkeys(LOCAL, 0)
    gen = {pair(*q[1:3]): q for q in pred}
    if len(gen) != len(pred) or len({pair(*t[1:3]) for t in truth}) != len(truth):
        raise ValueError("Multiple rules for a seam")
    for t, box in zip(truth, boxes, strict=True):
        q = gen[pair(*t[1:3])]
        a = t[0] == "gather"
        b = q[0] == "gather"
        k = kind(t, q)
        count["targets"] += a
        count["proposed"] += b
        count["right"] += k == "amount"
        count["missed"] += a and not b
        count["extra"] += b and not a
        count["reversed"] += a and b and k == "role"
        if jointly_possible(*box, [t]):
            count["possible"] += 1
            if not jointly_possible(*box, [t, q]):
                count["conflict"] += 1
                if k != "ease":
                    count[k + "_block"] += 1
    return count


def grade_one(task):
    f, meta, ref, old, d, exact, entry, prior_rules = task
    if not f.exists():
        mapping = dict(zip(RULES, ARMS, strict=True))
        plans = {k: entry["solutions"][v] for k, v in mapping.items()}
        target = contour_key(*structure(json.loads(ref["geometry_text"])))
        scores, trace = evaluate(
            ref, target, reference(ref), {"drawing": d, "solutions": plans}, exact
        )
        if scores["raw"] != old["raw"]:
            raise ValueError("Initial scores changed")
        post = {
            "direct": old["scores"]["independent"],
            **{v: scores[k] for k, v in mapping.items()},
        }
        truth = []
        boxes = []
        if old["raw"]["valid"]:
            truth = trace["initial"]["ops"]
            p = parse_output(compact(d["geometry"]), "geometry")[0]
            boxes = [
                tuple(individual(p.edge(k), 10.00001)[1] for k in pair(*t[1:3]))
                for t in truth
            ]
        if len(truth) != old["raw"]["matched"]:
            raise ValueError("Missing matched references")
        out = {}
        for m, rules in {"direct": prior_rules, **entry["rules"]}.items():
            check(post[m], old["raw"], exact)
            pred = expand(d["geometry"], rules) if old["raw"]["valid"] else []
            out[m] = {**post[m], **local_counts(truth, pred, boxes)}
        proof = {
            "initial": trace["initial"],
            **{m: trace[k] for k, m in mapping.items()},
        }
        record_json(
            f,
            json.loads(
                compact({**meta, "scores": out, "raw": old["raw"], "proof": proof})
            ),
        )
    row = read(f)
    if any(row[k] != v for k, v in meta.items()) or set(row["scores"]) != set(ALL):
        raise ValueError("Stale grade")
    del row["proof"]
    return row, f.name, digest(f)


def summarize(rows):
    table = []
    tests = []
    family = []
    for tag, g in groups(rows):
        raw = aggregate([r["raw"] for r in g], RAW)
        for m in ALL:
            v = [r["scores"][m] for r in g]
            table.append(
                {
                    "support": tag,
                    "n": len(g),
                    "method": m,
                    **{"raw_" + k: u for k, u in raw.items()},
                    **aggregate(v, FIELDS + LOCAL),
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
                                *LOCAL,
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
    return {"summary.csv": table, "pairs.csv": tests, "family.csv": family}


def run(paired, refs, base, draw, prior_grade, replay, pred, out, first, workers):
    part = "first" if first else "all"
    _, bf = prior(base)
    _, df = inputs(draw, "all", "verify_part_aux")
    gm, gf = inputs(prior_grade, "all", "verify_part_aux")
    rm, rf = inputs(replay, "all", "replay_part_plain")
    pm, pf = inputs(pred, part, "draw_incident_rules")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or pm["small"]
        or pm["paired"] != digest(paired / "paired.json")
        or not gm["refs"] == rm["refs"] == digest(refs)
        or pm["inputs"][1:] != [digest(t / "all/done.json") for t in (base, draw)]
        or rm["sources"][:2]
        != [digest(t / "all/done.json") for t in (draw, prior_grade)]
    ):
        raise ValueError("Wrong frozen archives")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **rm["helpers"],
                **signature(
                    (
                        "draw_incident_rules",
                        "grade_direct_control",
                        "audit_instruction_conflicts",
                        "minimum_seam_radius",
                        "train_incident_rules",
                        "draw_design_pool",
                        "audit_direct_feasibility",
                        "grade_port_stream",
                        "replay_part_plain",
                        "free_boundary_lengths",
                        "probe_free_boundary",
                        "score_joint_runs",
                        "summarize_visual_mates",
                    )
                ),
            },
            "checks": {
                k: digest(Path("sewable/eval") / k)
                for k in ("metrics.py", "sewability.py")
            },
            "reference": digest(replay / "all/done.json"),
            "pred": digest(pred / "protocol.json"),
            "refs": digest(refs),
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
        b, d, g, r, v = [
            checked(t, z, i)
            for t, z in (
                (base, bf),
                (draw, df),
                (prior_grade, gf),
                (replay, rf),
                (pred, pf),
            )
        ]
        orig, rules = prior_entry(d, b)
        if (
            r["input"] != gf[f.name]
            or g["input"] != df[f.name]
            or v["draw"] != df[f.name]
            or d["old"] != bf[f.name]
            or set(v["rules"]) != set(ARMS)
            or r["unseen"] != g["unseen"]
            or r["scores"]["independent"] != g["scores"]["sum"]["independent"]
        ):
            raise ValueError("Unpaired case")
        meta = {
            "source": stamp,
            "input": pf[f.name],
            "direct": rf[f.name],
            "rank": i,
            "unseen": r["unseen"],
            "population": r["population"],
        }
        tasks.append((f, meta, ref, r, orig, g["exact"]["sum"], v, rules))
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
    for k in ("paired", "refs", "base", "draw", "prior_grade", "replay", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    run(**vars(ap.parse_args()))
