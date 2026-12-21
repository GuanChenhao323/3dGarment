"""Count numerical repairs under one valid cyclic correspondence per restriction."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from scipy.optimize import linear_sum_assignment
from score_coupled_images import cohort

from experiments.structure import grade_bound_roles as prev
from sewable.gen.stitch_program import compact

model = prev.model
base = prev.base
STUDY = model.STUDY + "/amounts"
SPEC = Path("docs/retained-amounts.md")
SCORES = "fb201ecfc7aa9d4dbc56496c00ab62e41558e7685a8590e9c84bc8ff42cde07e"
KEYS = ("errors", "after_new", "after_retained", "after_gather")
CLASSES = ("only_new", "only_retained", "either", "both")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prior": prev.protocol(features, paired, refs),
        "scores": SCORES,
    }


def minimum(parts, target, changed):
    n = len(parts)
    if not n or n != len(target):
        raise ValueError("No compatible components")
    cost = np.full((len(KEYS), n, n), np.inf)
    for i, a in enumerate(parts):
        for j, b in enumerate(target):
            for root in b:
                mapping = prev.dist.extend(a, b, min(a), root)
                if mapping is None:
                    continue
                marks = prev.dist.cost(a, b, a, mapping)
                if any(q[0] < 3 for _, q in marks):
                    continue
                errors = [u for u, q in marks if q[0] < 4]
                retained = sum(u not in changed for u in errors)
                ease = sum(a[u][3][0] == "ease" for u in errors)
                cost[:, i, j] = np.minimum(
                    cost[:, i, j], [len(errors), retained, len(errors) - retained, ease]
                )
    return {
        k: int(m[linear_sum_assignment(m)].sum())
        for k, m in zip(KEYS, cost, strict=True)
    }


def classify(d):
    if not d["errors"]:
        return "full"
    if not d["after_new"]:
        return "either" if not d["after_retained"] else "only_new"
    return "only_retained" if not d["after_retained"] else "both"


def audit(plan, answer, ref, marks, novel):
    if not marks["direction"]:
        if marks["full"]:
            raise ValueError("Full without direction")
        return {"category": "role_or_structure"}
    shape = named(plan)
    changed = set()
    for (a, b, _), u, v in zip(
        shape[1], plan["operations"], answer["codes"], strict=True
    ):
        if u != v:
            if u and v and u[:2] == v[:2]:
                raise ValueError("Changed number on retained role")
            changed.update((a, b))
    if len(changed) != 2 * answer["changes"]:
        raise ValueError("Address mismatch")
    parts = rings(annotated(shape, ops=answer["codes"]), True)
    d = minimum(parts, ref, changed)
    if int(not d["errors"]) != marks["full"] or (
        novel and marks["inventory"] and d["errors"] != marks["amount_errors"]
    ):
        raise ValueError("Different amount score")
    if (
        d["errors"] < max(d.values())
        or d["after_new"] + d["after_retained"] > d["errors"]
    ):
        raise ValueError("Inconsistent lower bounds")
    return {"category": classify(d), **d}


def rows(features, root, paired, refs, ids):
    archives = []
    for folder, h, stamp in (
        (model.STUDY, prev.DRAW, model.protocol(features, paired)),
        (prev.STUDY, SCORES, prev.protocol(features, paired, refs)),
    ):
        v = prev.g.sp.verify(root / folder, h)
        if read(v[0] / "protocol.json") != stamp:
            raise ValueError("Stale projection")
        archives.append(v)
    all_scores = [checked(*archives[1], i) for i in range(1, 501)]
    for name, t in prev.tables(all_scores).items():
        if (
            render(t) != (archives[1][0] / "all" / name).read_bytes()
            or render(t) != Path("reports", name).read_bytes()
        ):
            raise ValueError("S49 aggregate drift")
    src = model.sources(features, root, paired)
    truth = cohort(paired, refs)
    for i in ids:
        score = all_scores[i - 1]
        draw = checked(*archives[0], i)
        key = f"case_{i:03d}.json"
        items, _, files = model.case(src, i)
        if score["input"][0] != archives[0][1][key] or draw["input"] != files:
            raise ValueError("Case drift")
        target = truth[i - 1]
        ann = annotated(
            prev.old.structure(json.loads(target["geometry_text"])),
            truth=prev.old.expected(*prev.old.reference(target)),
        )
        reference = rings(ann, True)
        out = {}
        for name, b in model.LAYOUT.items():
            z = score["scores"][name]
            before = score["scores"][b]
            v = audit(
                items[name][0], draw["outputs"][name], reference, z, score["novel"]
            )
            out[name] = {
                **v,
                **{
                    k: z[k]
                    for k in (
                        "inventory",
                        "ordered",
                        "direction",
                        "full",
                        "complete",
                        "full_rule",
                        "joint",
                    )
                },
                "prior_direction": before["direction"],
                "prior_full": before["full"],
                "prior_joint": before["joint"],
            }
        yield {
            "rank": i,
            "input": [a[1][key] for a in archives],
            "scores": out,
            "unseen": score["unseen"],
            "novel": score["novel"],
        }


def tables(data):
    result = []
    changes = []
    for scope, n in prev.g.TAGS.items():
        rows = [x for x in data if scope == "all" or x[scope]]
        if len(rows) != n:
            raise ValueError("Wrong denominator")
        for m in model.LAYOUT:
            v = [x["scores"][m] for x in rows]
            bad = [r for r in v if r["direction"] and not r["full"]]
            result.append(
                {
                    "scope": scope,
                    "method": m,
                    "n": n,
                    "direction": sum(r["direction"] for r in v),
                    "full": sum(r["full"] for r in v),
                    "failed": len(bad),
                    **{k: sum(r["category"] == k for r in bad) for k in CLASSES},
                    **{k: sum(r[k] for r in bad) for k in KEYS},
                    **{k + "_gain": sum(r[k] == 0 for r in bad) for k in KEYS[1:]},
                }
            )
            for a in (0, 1):
                for b in (0, 1):
                    u = [
                        x for x in v if (x["prior_direction"], x["direction"]) == (a, b)
                    ]
                    changes.append(
                        {
                            "scope": scope,
                            "method": m,
                            "before": a,
                            "after": b,
                            "n": len(u),
                            **{
                                k: sum(x[k] for x in u)
                                for k in (
                                    "prior_full",
                                    "full",
                                    "complete",
                                    "full_rule",
                                    "prior_joint",
                                    "joint",
                                )
                            },
                        }
                    )
    return {"retained_numbers.csv": result, "retained_transitions.csv": changes}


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
