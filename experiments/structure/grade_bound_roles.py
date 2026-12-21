"""Measure the transfer from unordered roles to actual commanded and verified geometry."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from scipy.optimize import linear_sum_assignment
from score_coupled_images import cohort

from experiments.structure import bind_contact_roles as model
from experiments.structure import check_contact_drawings as history
from experiments.structure import order_command_distance as dist
from sewable.gen.stitch_program import compact, expand

base = model.base
g = model.s.g
old = g.old
STUDY = model.STUDY + "/grade"
DRAW = "ae351f17a15df5360e15b36895b83ca63ac8db9c58c989ad4422cc1368d6006f"
GRADE = "05f31aea8959a9bf89d655d681049ebefb4ada0018756012a5c920927152502a"
METRICS = (
    "direction",
    "full",
    "common",
    "full_rule",
    "attached",
    "joint",
    "verified",
    "t2",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "source": model.protocol(features, paired),
        "roles": model.parent.protocol(features, paired, refs),
        "bind": DRAW,
        "label": GRADE,
        "prev": history.FULL,
        "drawing": history.replay.protocol(paired, refs),
        "distance": digest(Path(dist.__file__)),
    }


def amount_errors(parts, truth):
    """Minimum number of amount errors among alignments with every role correct."""
    matrix = np.full((len(parts), len(truth)), np.inf)
    for i, a in enumerate(parts):
        for j, b in enumerate(truth):
            for v in b:
                match = dist.extend(a, b, min(a), v)
                if match is None:
                    continue
                grades = [t[0] for _, t in dist.cost(a, b, a, match)]
                if all(y >= 3 for y in grades):
                    matrix[i, j] = min(matrix[i, j], sum(y < 4 for y in grades))
    if len(parts) != len(truth):
        raise ValueError("Missing component")
    return int(matrix[linear_sum_assignment(matrix)].sum())


def execute(entry, solution, codes, ref, target, prior, exact):
    d = entry["drawing"]
    obj = d["geometry"]
    start, tr, p = old.initial(d, *old.reference(ref), None)
    trace = old.as_trace(tr)
    if start["matched"] != prior["matched"] or start["complete"] != prior["complete"]:
        raise ValueError("Changed raw assignment")
    context = old.mapping_of(p, ref, trace)
    previous = restore(p, **entry["solutions"]["program"]["step"])
    baseline = old.program(
        previous,
        prior,
        expand(obj, entry["rules"]["program"]),
        target,
        obj["stitches"],
        trace,
        exact,
    )
    if any(baseline[k] != v for k, v in prior.items()):
        raise ValueError("Previous instruction check drift")
    ops = expand(obj, codes)
    attached = old.program(previous, prior, ops, target, obj["stitches"], trace, exact)
    z, q, post = old.geometry(
        p, context, trace, start, old.failures(p), solution, exact
    )
    new = old.program(q, z, ops, target, obj["stitches"], trace, exact)
    if new["peak_um"] > 10000 or attached["full_rule"] != new["full_rule"]:
        raise ValueError("Changed budget or truth")
    return (
        {k: new[k] for k in g.original.FIELDS},
        attached["joint"],
        {"initial": tr, "post": post},
    )


def rows(features, root, paired, refs, ids):
    src = model.sources(features, root, paired)
    pred = g.sp.verify(root / model.STUDY, DRAW)
    grade = g.sp.verify(root / model.parent.STUDY, GRADE)
    for a, t in (
        (pred, model.protocol(features, paired)),
        (grade, model.parent.protocol(features, paired, refs)),
    ):
        if read(a[0] / "protocol.json") != t:
            raise ValueError("Source changed")
    truth = cohort(paired, refs)
    for row in history.validated(root, paired, refs):
        i = row["rank"]
        if i not in ids:
            continue
        rec, labels = [checked(*a, i) for a in (pred, grade)]
        items, predicted, files = model.case(src, i)
        if (
            rec["input"] != files
            or row["input"] != files[1]
            or labels["input"][0] != files[0]
            or row["novel"] != labels["novel"]
        ):
            raise ValueError("Unpaired")
        ref = truth[i - 1]
        target = old.expected(*old.reference(ref))
        annotated_truth = annotated(
            old.structure(json.loads(ref["geometry_text"])), truth=target
        )
        order, exact = rings(annotated_truth, True), rings(annotated_truth, False)
        scores = {}
        proof = {}
        for m, k in model.LAYOUT.items():
            original = row["scores"][k]["program"]
            discrete = row["discrete"][k]
            plan, entry = items[m]
            answer = rec["outputs"][m]
            changed = answer.get("changes", 0)
            active = original
            att = original["joint"]
            before = dict(
                zip(
                    g.CYCLIC,
                    [
                        discrete[j]
                        for j in (
                            "oriented",
                            "kind",
                            "direction",
                            "full",
                            "exact",
                            "common",
                        )
                    ],
                    strict=True,
                )
            )
            after = before
            if entry is not None:
                shape = named(plan)
                if g.cyclic(shape, plan["operations"], order, exact) != before:
                    raise ValueError("Original cyclic check drift")
                after = g.cyclic(shape, answer["codes"], order, exact)
                if (
                    model.m.pack(
                        *model.s.bundles(annotated(shape, ops=answer["codes"]))
                    )
                    != predicted[m]
                ):
                    raise ValueError("Wrong inventory")
                if changed:
                    active, att, proof[m] = execute(
                        entry,
                        answer["solution"],
                        answer["codes"],
                        ref,
                        target,
                        original,
                        discrete["exact"],
                    )
            elif (
                answer["rejection"] != plan["failure"]
                or not original["generation_rejected"]
            ):
                raise ValueError("Rejection drift")
            scores[k] = {
                **original,
                **before,
                "attached": original["joint"],
                "changes": 0,
            }
            scores[m] = {**active, **after, "attached": att, "changes": changed}
            v = labels["scores"][m]
            if after["direction"] > v["directed"] or after["kind"] > v["kind"]:
                raise ValueError("Invalid relaxation")
            errors = 0
            if row["novel"] and v["directed"]:
                if m != "count" or predicted[m] != predicted["joint"]:
                    raise ValueError("Different S48 cases")
                if after["direction"]:
                    errors = amount_errors(
                        rings(annotated(shape, ops=answer["codes"]), True), order
                    )
                    if int(not errors) != after["full"]:
                        raise ValueError("Amount mismatch")
            scores[m].update(inventory=v["directed"], amount_errors=errors)
        key = f"case_{i:03d}.json"
        yield {
            "rank": i,
            "input": [pred[1][key], grade[1][key]],
            "scores": scores,
            "proof": proof,
            **{k: row[k] for k in ("unseen", "novel", "group")},
        }


def tables(rows):
    scores, pairs, gates, focus = [], [], [], []
    for scope, n in g.TAGS.items():
        sub = [r for r in rows if scope == "all" or r[scope]]
        if len(sub) != n:
            raise ValueError("Wrong denominator")
        for m, b in model.LAYOUT.items():
            for k in (b, m):
                block = [x["scores"][k] for x in sub]
                fields = (*g.original.FIELDS, *g.CYCLIC, "attached", "changes")
                z = {t: sum(v[t] for v in block) for t in fields}
                z["changed"] = sum(v["changes"] > 0 for v in block)
                z["peak_um"] = max(v["peak_um"] for v in block)
                for key in ("iou_ppm", "f1_ppm"):
                    z[key] = round(z[key] / n)
                scores.append({"scope": scope, "method": k, "n": n, **z})
            x = np.array(
                [[r["scores"][m][k] - r["scores"][b][k] for k in METRICS] for r in sub]
            )
            est = cluster(
                [r["group"] for r in sub],
                x * np.array([1e-6 if k.endswith("_ppm") else 1 for k in METRICS]),
            )
            for k, t, c in zip(METRICS, x.T, est, strict=True):
                pairs.append(
                    {
                        "scope": scope,
                        "method": m,
                        "control": b,
                        "metric": k,
                        "rise": int(sum(t > 0)),
                        "fall": int(sum(t < 0)),
                        **{
                            field: c[field]
                            for field in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
            if scope == "all":
                a, d = scores[-2:]
                eq = dict(zip(METRICS, est, strict=True))
                change = d["joint"] - a["joint"]
                gates.append(
                    {
                        "method": m,
                        "gain": change,
                        "advance": int(
                            change >= 5
                            and eq["joint"]["lo_ppm"] > 0
                            and d["verified"] >= a["verified"]
                            and d["t1_fail"] <= a["t1_fail"]
                            and min(eq[k]["delta_ppm"] for k in ("iou_ppm", "f1_ppm"))
                            >= -2000
                        ),
                    }
                )
            if scope == "novel" and m == "count":
                hits = [x for x in sub if x["scores"][m]["inventory"]]
                if len(hits) != 2:
                    raise ValueError("Missing novel wins")
                for k in (b, m):
                    focus.append(
                        {
                            "method": k,
                            "n": len(hits),
                            **{
                                key: sum(x["scores"][k].get(key, 0) for x in hits)
                                for key in (
                                    "generation_rejected",
                                    *g.CYCLIC,
                                    "matched",
                                    "complete",
                                    "full_rule",
                                    "self_pass",
                                    "verified",
                                    "joint",
                                    "over",
                                )
                            },
                        }
                    )
    return {
        "bound_role_scores.csv": scores,
        "bound_role_pairs.csv": pairs,
        "bound_role_gate.csv": gates,
        "bound_role_novel.csv": [
            {
                **q,
                "amount_errors": sum(
                    r["scores"]["count"]["amount_errors"] for r in rows
                )
                if q["method"] == "count"
                else -1,
            }
            for q in focus
        ],
    }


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
