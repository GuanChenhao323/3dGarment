"""Correct only numerically wrong requests on independently matched generated patterns."""

import argparse
import json
from pathlib import Path

import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import optimize, restore
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import agreement, pair

from experiments.structure import retained_amounts as audit
from sewable.gen.stitch_program import compact, expand

prev = audit.prev
model = prev.model
old = prev.old
base = prev.base
STUDY = model.STUDY + "/rescue"
SPEC = Path("docs/matched-amount-rescue.md")
STAGES = ("incomplete", "correct", "role", "eligible")
OUTCOMES = ("passed", "outside", "residual", "cut", "rematch", "other", "rejected")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "grade": audit.SCORES,
        "source": prev.protocol(features, paired, refs),
        "solver": digest(Path(old.__file__)),
    }


def correct(ops, original, links, target):
    fixed = []
    edits = []
    for j, (op, prior, link) in enumerate(zip(ops, original, links, strict=True)):
        if link["source"] != "gt_match":
            raise ValueError("Requires complete assignment")
        kind, _, value, length = target[pair(*link["gt"])]
        if kind != op[0]:
            raise ValueError("Type drift")
        if agreement(kind, value, length, op, tuple(op[1])).get("three"):
            fixed.append(op)
        else:
            if kind == "seam_equal":
                raise ValueError("Incorrect equality")
            edits.append((j, kind, op == prior))
            fixed.append([*op[:3], value])
    return fixed, edits


def project(entry, answer, ref, saved):
    d = entry["drawing"]
    obj = d["geometry"]
    truth = old.reference(ref)
    target = old.expected(*truth)
    start, tr, p = old.initial(d, *truth, None)
    trace = old.as_trace(tr)
    if not start["complete"] or start["matched"] != saved["matched"]:
        raise ValueError("Lost assignment")
    links = trace["correspondence"]
    ops = expand(obj, answer["codes"])
    previous = expand(obj, entry["rules"]["program"])
    z = old.score(target, obj["stitches"], ops, links)["all"]
    if z["full_rule"] or not z["complete"]:
        raise ValueError("Not a candidate")
    if not z["full_side"]:
        return {"stage": "role"}
    fixed, edits = correct(ops, previous, links, target)
    if (
        not edits
        or not old.score(target, obj["stitches"], fixed, links)["all"]["full_rule"]
    ):
        raise ValueError("Incorrect numerical intervention")
    original = answer.get("solution", entry["solutions"]["program"])
    q = restore(p, **original["step"])
    exact = saved["positions"]
    attached = old.program(q, saved, fixed, target, obj["stitches"], trace, exact)
    ordered = sorted(fixed, key=lambda op: sorted(op[1:3]))
    solution = old.attempt(p, ordered, True, True)
    ctx = old.mapping_of(p, ref, trace)
    geom, q, post = old.geometry(p, ctx, trace, start, old.failures(p), solution, exact)
    result = old.program(q, geom, fixed, target, obj["stitches"], trace, exact)
    if result["peak_um"] > 10000 or not result["full_rule"]:
        raise ValueError("Wrong budget or addresses")
    radius = None
    if result["joint"]:
        outcome = "passed"
    elif not result["valid"]:
        outcome = "rejected"
    elif result["over"]:
        trial = optimize(p, ordered, turn=True, hard=True)
        radius = None if trial is None else trial["radius"]
        outcome = "outside" if radius is None or radius > 10.00001 else "residual"
    elif result["t1_fail"]:
        outcome = "cut"
    elif not result["stable_cut"]:
        outcome = "rematch"
    else:
        outcome = "other"
    return {
        "stage": "eligible",
        "outcome": outcome,
        "edits": edits,
        "inherited": int(all(k == "gather" and same for _, k, same in edits)),
        "attached": attached["joint"],
        "radius": radius,
        "initial": tr,
        "solution": solution,
        "post": post,
        "ops": fixed,
        "score": result,
    }


def rows(features, root, paired, refs, ids):
    src = model.sources(features, root, paired)
    pred = prev.g.sp.verify(root / model.STUDY, prev.DRAW)
    grade = prev.g.sp.verify(root / prev.STUDY, audit.SCORES)
    for a, t in (
        (pred, model.protocol(features, paired)),
        (grade, prev.protocol(features, paired, refs)),
    ):
        if read(a[0] / "protocol.json") != t:
            raise ValueError("Stale scores")
    truth = cohort(paired, refs)
    for i in ids:
        key = f"case_{i:03d}.json"
        draw, label = [checked(*a, i) for a in (pred, grade)]
        entries, _, proof = model.case(src, i)
        if proof != draw["input"] or label["input"][0] != pred[1][key]:
            raise ValueError("Wrong sources")
        data = {}
        for name in model.LAYOUT:
            z = label["scores"][name]
            if not z["complete"]:
                x = {"stage": "incomplete"}
            elif z["full_rule"]:
                x = {"stage": "correct"}
            else:
                x = project(entries[name][1], draw["outputs"][name], truth[i - 1], z)
            data[name] = {
                **x,
                "prior": z["joint"],
                "inventory": z["inventory"],
                "direction": z["direction"],
            }
        yield {
            "rank": i,
            "input": [pred[1][key], grade[1][key]],
            "scores": data,
            "unseen": label["unseen"],
            "novel": label["novel"],
        }


def tables(rows):
    counts = []
    for scope, n in prev.g.TAGS.items():
        group = [x for x in rows if scope == "all" or x[scope]]
        if len(group) != n:
            raise ValueError("Cohort drift")
        for name in model.LAYOUT:
            v = [x["scores"][name] for x in group]
            eligible = [r for r in v if r["stage"] == "eligible"]
            subset = [r for r in eligible if r["inherited"]]
            gain = sum(x["outcome"] == "passed" for x in subset)
            counts.append(
                {
                    "scope": scope,
                    "method": name,
                    "n": n,
                    "prior": sum(r["prior"] for r in v),
                    **{k: sum(x["stage"] == k for x in v) for k in STAGES},
                    **{k: sum(x["outcome"] == k for x in eligible) for k in OUTCOMES},
                    "edits": sum(len(x["edits"]) for x in eligible),
                    "attached": sum(r["attached"] for r in eligible),
                    "inherited": len(subset),
                    "rescued": gain,
                    "inherited_outside": sum(r["outcome"] == "outside" for r in subset),
                    "inherited_direction": sum(r["direction"] for r in subset),
                    "inherited_edits": sum(len(x["edits"]) for x in subset),
                    "peak_um": max(
                        (x["score"]["peak_um"] for x in eligible), default=0
                    ),
                }
            )
    return {"matched_amount_rescue.csv": counts}


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(features, root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
        if i % 25 == 0:
            print(i, flush=True)
    if not any(r["scores"] for r in result):
        raise ValueError("No parent")
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
