"""Project with two available instructions, then open reference declarations for scoring."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from bound_paired_assignments import DRAW, LOOK
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked as archived
from grade_external_8b import drawings
from paired_controls import references
from paired_endpoint import DEVELOPMENT, PLAN, cohort, locked
from predict_stitch_program import collect, digest, record_json
from rematch_coupled_images import audit
from score_coupled_images import displacement
from score_joint_runs import effect
from score_stitch_program import checked, matched_ops, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_stitch_alternatives import solve
from summarize_visual_mates import interval
from trace_paired_policy_disagreement import operations

from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact

FIELDS = (
    "generation_rejected",
    "complete",
    "matched",
    "correct",
    "full_rule",
    "t2",
    "strict",
    "verified",
    "own",
    "joint",
    "over",
    "repair",
    "harm",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
    "lost",
    "reassigned",
)
METRICS = (
    "verified",
    "joint",
    "t2",
    "strict",
    "own",
    "repair",
    "harm",
    "iou_ppm",
    "f1_ppm",
)
READERS = ("procedure", "emitted")


def project(text, item, check=False):
    states = drawings(text, "program", item)
    p = states["raw"][1]
    if p is None:
        return {"status": "generation_rejected"}
    a, b = [operations(item, k) for k in READERS]
    if check:
        for k, ops in zip(READERS, (a, b), strict=True):
            if displacement(states[k][1], solve(p, ops, ops)) > 1e-7:
                raise ValueError("Failed single-policy replay")
    q = solve(p, b, a)
    motion = displacement(p, q)
    if not motion <= 10.00001:
        raise ValueError("Motion budget")
    for op in a + b:
        if residual(p, op) <= 3 < residual(q, op):
            raise ValueError("Failed protection")
    return {
        "status": "ok",
        "motion": motion,
        "vertices": {k: v.vertices.tolist() for k, v in q.panels.items()},
    }


def evaluate(text, item, old, proposal, target):
    states = drawings(text, "program", item)
    p = states["raw"][1]
    base = {k: {z: old["results"]["program_" + k][z] for z in FIELDS} for k in READERS}
    if p is None:
        if proposal != {"status": "generation_rejected"} or not all(
            row["generation_rejected"] for row in base.values()
        ):
            raise ValueError("Inconsistent rejection")
        return {**base, "shared": base["emitted"].copy()}, {}
    if proposal["status"] != "ok" or set(p.panels) != set(proposal["vertices"]):
        raise ValueError("Different panels")
    q = p.copy()
    for name, v in q.panels.items():
        v.vertices[:] = proposal["vertices"][name]
        v.sync_edges()
    if (
        abs(displacement(p, q) - proposal["motion"]) > 1e-7
        or proposal["motion"] > 10.00001
    ):
        raise ValueError("Wrong motion")
    rules, info = intent_transfer(p, *target)
    links = info["per_stitch"]
    if links != old["proof"]["program"]["initial"]:
        raise ValueError("Changed initial map")
    oracle = matched_ops(rules)
    matched = {pair(*x[1:3]) for x in oracle}
    ops = operations(item, "emitted")
    _, before, seen0 = checked(p, rules)
    report, after, seen = checked(q, rules)
    keys = {pair(s.a, s.b) for s in p.stitches}
    if keys != seen or keys != seen0 or len(matched) != base["emitted"]["matched"]:
        raise ValueError("Missing check")
    post, proof = audit(q, *target, links)
    t2 = int(bool(matched) and t2_from_report(report))
    cut = int(report["summary"]["T1"]["status"] == "fail")
    over = sum(int(residual(q, x) > 3) for x in oracle)
    complete = base["emitted"]["complete"]
    ok = int(
        complete
        and t2
        and not cut
        and not over
        and post["post_directed"]
        and post["same_match"] == len(keys)
    )
    own = int(bool(ops) and all(residual(q, x) <= 3 for x in ops))
    row = dict(
        base["emitted"],
        t2=t2,
        strict=t2 * complete,
        verified=ok,
        own=own,
        joint=ok * own * base["emitted"]["full_rule"],
        over=over,
        repair=len((after - before) & matched),
        harm=len((before - after) & matched),
        t1_fail=cut,
        **{k: post[k] for k in ("lost", "reassigned", "iou_ppm", "f1_ppm")},
    )
    if not displacement(q, states["emitted"][1]) and row != base["emitted"]:
        raise ValueError("Baseline replay changed")
    return {**base, "shared": row}, proof


def tables(rows):
    counts = []
    pairs = []
    for tag in ("all", "complete", "incomplete"):
        g = [
            r
            for r in rows
            if tag == "all" or r["emitted"]["complete"] == int(tag == "complete")
        ]
        if not g:
            continue
        for m in (*READERS, "shared"):
            v = {k: sum(r[m][k] for r in g) for k in FIELDS}
            for k in ("iou_ppm", "f1_ppm"):
                v[k] = round(v[k] / len(g))
            counts.append(dict(support=tag, method=m, n=len(g), **v))
        for b in READERS:
            delta = np.array(
                [
                    [
                        (r["shared"][k] - r[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in METRICS
                    ]
                    for r in g
                ]
            )
            for k, d, c in zip(METRICS, delta.T, interval(delta), strict=True):
                t = effect(tag, "shared", b, k, d, c)
                if k.endswith("_ppm") or k in ("repair", "harm"):
                    t["p_ppm"] = ""
                pairs.append(t)
    return {"scores.csv": counts, "pairs.csv": pairs}


def run(validation, draw, root, first, refs=None, lookup=None):
    blind = refs is None
    if blind != (lookup is None) or not root.resolve().is_relative_to(
        (Path.home() / "sim_outputs").resolve()
    ):
        raise ValueError("Wrong mode or output")
    part = "first" if first else "all"
    stage = "blind" if blind else "grade"
    stamp = locked(validation / "graded.json", DEVELOPMENT)
    data = locked(
        validation / "inputs.json", locked(validation / "plan.json", PLAN)["inputs"]
    )
    cohort(data, "val", 500)
    proof = locked(validation / "grade/protocol.json", stamp["protocol"])
    spec, texts = collect(validation, "program", data)
    if (
        spec != proof["program"]
        or hashlib.sha256(compact(texts).encode()).hexdigest() != proof["texts"][1]
        or digest(draw / "all/done.json") != DRAW
    ):
        raise ValueError("Changed Program outputs")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    cases = data["cases"][: 8 if first else 500]
    meta = {
        "code": digest(Path(__file__)),
        "draw": DRAW,
        "validation": DEVELOPMENT,
        "stage": stage,
        "helpers": signature(
            (
                "solve_stitch_alternatives",
                "solve_local_seam_graph",
                "trace_paired_policy_disagreement",
                "grade_external_8b",
                "score_stitch_program",
                "rematch_coupled_images",
                "score_coupled_images",
                "paired_controls",
                "paired_endpoint",
                "score_joint_runs",
                "summarize_visual_mates",
            )
        ),
    }
    if not blind:
        bdir = root / "blind"
        cfg, bf = inputs(bdir, part, "compare_stitch_alternatives")
        if (
            cfg != {**meta, "stage": "blind"}
            or len(bf) != len(cases)
            or digest(lookup / "all/done.json") != LOOK
            or digest(refs) != proof["reference"]
        ):
            raise ValueError("Unsealed blind outputs")
        _, lf = inputs(lookup, "all", "grade_stitch_addresses")
        targets = references(cases, "val", refs)
        meta.update(blind=digest(bdir / "protocol.json"), lookup=LOOK)
    out = root / stage
    out.mkdir(parents=True, exist_ok=True)
    record_json(out / "protocol.json", meta)
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "compare_stitch_alternatives")[1]
    files = {}
    rows = []
    for c in cases:
        i = c["rank"]
        name = f"case_{i:03d}.json"
        d = archived(draw, df, i)
        if d["design"] != c["design_id"]:
            raise ValueError("Wrong drawing")
        item = d["drawings"]["program"]
        if pilot and i <= 8:
            obj = archived(out, pilot, i)
        else:
            obj = {"rank": i, "source": h, "input": df[name]}
            if blind:
                obj["proposal"] = project(texts[i - 1], item, check=first)
            else:
                old = archived(lookup, lf, i)
                proposal = archived(bdir, bf, i)
                if proposal["input"] != df[name] or old["input"] != df[name]:
                    raise ValueError("Crossed inputs")
                obj["projection"] = bf[name]
                obj["results"], obj["proof"] = evaluate(
                    texts[i - 1],
                    item,
                    old,
                    proposal["proposal"],
                    reference(targets[c["garment_id"]]),
                )
        if obj["input"] != df[name] or (not blind and obj["projection"] != bf[name]):
            raise ValueError("Pilot changed")
        record_json(out / name, obj)
        files[name] = digest(out / name)
        if not blind:
            rows.append(obj["results"])
    finish(out, part, files, None if blind else tables(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "draw", "root"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--refs", type=Path)
    parser.add_argument("--lookup", type=Path)
    parser.add_argument("--first", action="store_true")
    run(**vars(parser.parse_args()))
