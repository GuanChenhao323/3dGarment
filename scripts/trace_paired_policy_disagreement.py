"""Reconcile two sealed policies at every stitch of the same 8B Program drawing."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from bound_paired_assignments import DRAW, LOOK
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked as archived
from grade_external_8b import drawings
from paired_controls import references
from paired_endpoint import DEVELOPMENT, PLAN, cohort, locked
from predict_stitch_program import collect, digest, record_json
from score_rule_recovery import agreement, expected
from score_stitch_program import checked, reference
from seam_fragments import signature

from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact

METHODS = ("procedure", "emitted")
KINDS = ("seam_equal", "ease", "gather", "other_gather", "unmatched")
OUTCOMES = (
    "n",
    "raw",
    "proc",
    "emit",
    "proc_fix",
    "proc_harm",
    "emit_fix",
    "emit_harm",
    "proc_only",
    "emit_only",
    "proc_correct",
    "emit_correct",
    "both_correct",
    "either_correct",
)
FIELDS = (
    "n",
    "rejected",
    "complete",
    "same",
    "proc_full",
    "emit_full",
    "either_full",
    "select_full",
    "proc_verified",
    "emit_verified",
    "either_verified",
    "proc_joint",
    "emit_joint",
    "either_joint",
)


def operations(item, method):
    v = item["variants"][method]
    if "owner" in v:
        v = item["variants"][v["owner"]]
    if v["status"] != "ok":
        raise ValueError("Unexpected projection failure")
    return v["operations"]


def category(a, b):
    if a[0] != b[0]:
        return "type"
    if a[0] == "seam_equal":
        return "same"
    if tuple(a[1]) != tuple(b[1]):
        return "donor"
    return "same" if a[3] == b[3] else "value"


def label(stitch, link, labels, ops):
    if link["source"] == "unmatched":
        return "unmatched", 0, 0
    if link["source"] != "gt_match":
        raise ValueError("Unexpected source")
    ga, gb = link["gt"]
    kind, donor, value, length = labels[pair(ga, gb)]
    side = tuple(stitch.a if tuple(ga) == donor else stitch.b)
    hits = [agreement(kind, value, length, x, side).get("three", 0) for x in ops]
    if kind == "gather" and abs(value - 1.1) > 1e-6:
        kind = "other_gather"
    return kind, *hits


def event(raw, a, b, u, v):
    return (
        1,
        raw,
        a,
        b,
        (1 - raw) * a,
        raw * (1 - a),
        (1 - raw) * b,
        raw * (1 - b),
        a * (1 - b),
        b * (1 - a),
        u,
        v,
        u * v,
        max(u, v),
    )


def trace(text, item, old, target):
    saved = [old["results"]["program_" + m] for m in METHODS]
    states = drawings(text, "program", item)
    p = states["raw"][1]
    design = dict.fromkeys(FIELDS, 0)
    design["n"] = 1
    if p is None:
        if not all(r["generation_rejected"] and not r["complete"] for r in saved):
            raise ValueError("Rejection changed")
        design["rejected"] = 1
        return {"design": design, "events": []}
    rules, info = intent_transfer(p, *target)
    links = info["per_stitch"]
    if links != old["proof"]["program"]["initial"]:
        raise ValueError("Transfer changed")
    labels = expected(*target)
    maps = [{pair(*op[1:3]): op for op in operations(item, k)} for k in METHODS]
    keys = {pair(s.a, s.b) for s in p.stitches}
    flags = {}
    for k in ("raw", *METHODS):
        report, passed, seen = checked(states[k][1], rules)
        if seen != keys:
            raise ValueError("Missing checks")
        if (
            k != "raw"
            and int(info["n_gt_match"] > 0 and t2_from_report(report))
            != saved[METHODS.index(k)]["t2"]
        ):
            raise ValueError("Wrong T2")
        flags[k] = passed
    rows = []
    for i, (s, link) in enumerate(zip(p.stitches, links, strict=True)):
        if link["stitch"] != i:
            raise ValueError("Wrong stitch")
        key = pair(s.a, s.b)
        a, b = [v[key] for v in maps]
        kind, u, v = label(s, link, labels, (a, b))
        values = event(*(int(key in flags[k]) for k in ("raw", *METHODS)), u, v)
        rows.append([kind, category(a, b), a[0], b[0], *values])
    matched = [r for r in rows if r[0] != "unmatched"]
    full = int(0 < len(labels) == len(rows) == len(matched))
    design.update(
        complete=full,
        same=int(all(r[1] == "same" for r in rows)),
        select_full=int(full and all(r[-1] for r in rows)),
    )
    for prefix, r in zip(("proc", "emit"), saved, strict=True):
        for suffix, col in (
            ("correct", "correct"),
            ("fix", "repair"),
            ("harm", "harm"),
        ):
            if (
                sum(z[4 + OUTCOMES.index(prefix + "_" + suffix)] for z in matched)
                != r[col]
            ):
                raise ValueError("Stitch replay changed " + prefix + suffix)
        if (
            len(matched) != r["matched"]
            or full != r["complete"]
            or int(full and r["correct"] == len(labels)) != r["full_rule"]
        ):
            raise ValueError("Different coverage")
        design.update(
            {
                prefix + "_full": r["full_rule"],
                prefix + "_verified": r["verified"],
                prefix + "_joint": r["joint"],
            }
        )
    for k in ("full", "verified", "joint"):
        design["either_" + k] = max(design["proc_" + k], design["emit_" + k])
    return {"design": design, "events": rows}


def tables(rows):
    tallies = {}
    designs = []
    for tag in ("all", "complete", "incomplete"):
        group = [
            r
            for r in rows
            if tag == "all" or r["design"]["complete"] == int(tag == "complete")
        ]
        designs.append(
            {"support": tag, **{k: sum(r["design"][k] for r in group) for k in FIELDS}}
        )
        for r in group:
            for kind, change, a, b, *values in r["events"]:
                for axis, bucket in (
                    ("reference", kind),
                    ("change", change),
                    ("pair", a + "_" + b),
                ):
                    match = "unmatched" if kind == "unmatched" else "matched"
                    key = (tag, match, axis, bucket)
                    tallies.setdefault(key, Counter()).update(
                        dict(zip(OUTCOMES, values, strict=True))
                    )
    seams = [
        dict(support=s, match=m, axis=a, bucket=b, **tallies[(s, m, a, b)])
        for s, m, a, b in sorted(tallies)
    ]
    return {"designs.csv": designs, "seams.csv": seams}


def study(validation, refs, draw, lookup):
    stamp = locked(validation / "graded.json", DEVELOPMENT)
    plan = locked(validation / "plan.json", PLAN)
    data = locked(validation / "inputs.json", plan["inputs"])
    cohort(data, "val", 500)
    proof = locked(validation / "grade/protocol.json", stamp["protocol"])
    if (
        digest(refs) != proof["reference"]
        or digest(draw / "all/done.json") != DRAW
        or digest(lookup / "all/done.json") != LOOK
    ):
        raise ValueError("Development only")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    meta, lf = inputs(lookup, "all", "grade_stitch_addresses")
    spec, texts = collect(validation, "program", data)
    if (
        meta["refs"] != proof["reference"]
        or meta["draw"] != digest(draw / "protocol.json")
        or spec != proof["program"]
        or hashlib.sha256(compact(texts).encode()).hexdigest() != proof["texts"][1]
    ):
        raise ValueError("Different comparison")
    return data["cases"], texts, df, lf


def run(validation, refs, draw, lookup, out, first):
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Home only")
    cases, texts, df, lf = study(validation, refs, draw, lookup)
    if first:
        cases = cases[:8]
    targets = references(cases, "val", refs)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "validation": DEVELOPMENT,
            "draw": DRAW,
            "lookup": LOOK,
            "helpers": signature(
                (
                    "bound_paired_assignments",
                    "grade_external_8b",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "paired_controls",
                    "paired_endpoint",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    pilot = (
        None if first else inputs(out, "first", "trace_paired_policy_disagreement")[1]
    )
    files = {}
    rows = []
    for c in cases:
        i = c["rank"]
        name = f"case_{i:03d}.json"
        d = archived(draw, df, i)
        old = archived(lookup, lf, i)
        if d["design"] != c["design_id"] or old["input"] != df[name]:
            raise ValueError("Wrong input")
        if pilot and i <= 8:
            obj = archived(out, pilot, i)
        else:
            result = trace(
                texts[i - 1],
                d["drawings"]["program"],
                old,
                reference(targets[c["garment_id"]]),
            )
            obj = {"source": h, "rank": i, "input": lf[name], "result": result}
            record_json(out / name, obj)
        if obj["input"] != lf[name]:
            raise ValueError("Changed pilot")
        files[name] = digest(out / name)
        rows.append(obj["result"])
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "refs", "draw", "lookup", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
