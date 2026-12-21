"""Privileged re-projection of the fully assigned S29 image predictions only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import optimize, restore
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import parse_output

from experiments.structure import role_vote_capacity as cap
from sewable.gen.stitch_program import compact

r, g, s = cap.r, cap.g, cap.s
base, old = g.base, g.old
STUDY = r.STUDY + "/declared_v2"
SPEC = Path("docs/declared-projection.md")
SPLITS = {"correct": 92, "amount": 40, "role": 47, "incomplete": 321}
FAILS = ("passed", "rejected", "outside", "residual", "cut", "rematch", "t2_only")
METRICS = ("joint", "verified", "t2", "t1_fail", "iou_ppm", "f1_ppm")
FIELDS = (
    *METRICS,
    "self_pass",
    "matched",
    "over",
    "fixed",
    "harmed",
    "lost",
    "reassigned",
    "solver_failed",
    "relation_rejected",
    "peak_um",
    "exact_joint",
)


def protocol(features, paired, refs):
    return {
        "plan": digest(SPEC),
        "code": digest(Path(__file__)),
        "roles": cap.FULL,
        "source": r.protocol(features, paired, refs),
    }


def split(complete, side, rule):
    if not 0 <= rule <= side <= complete <= 1:
        raise ValueError("Inconsistent assignment")
    return (
        "correct"
        if rule
        else "amount"
        if side
        else "role"
        if complete
        else "incomplete"
    )


def outcome(v, radius):
    if v["joint"]:
        return "passed"
    if not v["valid"]:
        return "rejected"
    if v["over"]:
        return "outside" if radius is None or radius > 10.00001 else "residual"
    if v["t1_fail"]:
        return "cut"
    return "rematch" if not v["stable_cut"] else "t2_only"


def project(entry, prior, ref):
    obj = entry["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    exact = int(
        old.contour_key(*old.structure(obj))
        == old.contour_key(*old.structure(json.loads(ref["geometry_text"])))
    )
    trace = old.as_trace(prior["proof"]["initial"])
    ctx = old.mapping_of(p, ref, trace)
    target = old.expected(*ctx[:2])
    ops = old.declarations(p, trace["oracle"])
    start = prior["scores"]["raw"]
    saved = prior["scores"]["program"]
    if (
        not len(ops) == len(target) == start["matched"] == len(trace["oracle"])
        or sorted(old.compare(p, trace["oracle"])) != trace["before"]
    ):
        raise ValueError("Invalid complete assignment")
    q = restore(p, **entry["solutions"]["program"]["step"])
    attached = old.program(q, saved, ops, target, obj["stitches"], trace, exact)
    if attached["joint"] != saved["verified"] or attached["self_bad"] != saved["over"]:
        raise ValueError("Attachment drift")
    hard = optimize(p, ops, turn=True, hard=True)
    radius = None if hard is None else hard["radius"]
    sol = old.attempt(p, ops, True, True)
    z, q, proof = old.geometry(p, ctx, trace, start, old.failures(p), sol, exact)
    v = old.program(q, z, ops, target, obj["stitches"], trace, exact)
    if v["full_rule"] != 1 or v["joint"] != v["verified"] or v["peak_um"] > 10000:
        raise ValueError("Transfer or budget error")
    if v["valid"] and (
        v["over"] != v["self_bad"]
        or (not v["over"] and (radius is None or radius > 10.00001))
    ):
        raise ValueError("Inconsistent radius or residual")
    return v, {
        "attached": attached["joint"],
        "reason": outcome(v, radius),
        "radius": radius,
        "ops": ops,
        "solution": sol,
        "post": proof,
    }


def rows(features, root, paired, refs, ids):
    src = s.sources(features, root, paired)
    archives = []
    for folder, h, stamp in (
        (r.STUDY, cap.FULL, r.protocol(features, paired, refs)),
        (g.STUDY, r.check.FULL, g.protocol(features, paired, refs)),
        (s.STUDY, g.DRAW, s.protocol(features, paired)),
    ):
        a = s.verify(root / folder, h)
        if read(a[0] / "protocol.json") != stamp:
            raise ValueError("Source drift")
        archives.append(a)
    truth = cohort(paired, refs)
    for i in ids:
        roles, prior, solved = [checked(*a, i) for a in archives]
        k = f"case_{i:03d}.json"
        files = [a[1][k] for a in archives]
        head, entry, codes, proof, _ = s.case(src, i)
        if (
            roles["input"][1:] != files[1:]
            or prior["input"] != files[2]
            or solved["input"] != proof
            or head != prior["head"]
            or s.resolve(entry, codes, solved)["program"]
            != entry["solutions"]["program"]
        ):
            raise ValueError("Broken provenance")
        saved = prior["scores"]["program"]
        a = roles["scores"]["program"]
        if a["full_rule"] != saved["full_rule"] or a["on_program"] != saved["joint"]:
            raise ValueError("Score drift")
        tag = split(saved["complete"], a["full_side"], a["full_rule"])
        if tag == "incomplete":
            if saved["verified"] or saved["joint"]:
                raise ValueError("Incomplete success")
            v, detail = saved, {"reason": "incomplete", "attached": 0}
        else:
            v, detail = project(entry, prior, truth[i - 1])
        scores = {
            m: {k: z[k] for k in FIELDS}
            for m, z in (("program", saved), ("declared", v))
        }
        yield dict(
            rank=i,
            input=files,
            head=head,
            stratum=tag,
            scores=scores,
            detail=detail,
            **{k: prior[k] for k in ("group", "novel", "unseen")},
        )


def tables(result):
    scores, pairs, causes = [], [], []
    for scope, n in {**g.TAGS, **SPLITS, "complete": 179}.items():
        sub = [
            z
            for z in result
            if scope == "all"
            or (scope == "complete" and z["stratum"] != "incomplete")
            or z["stratum"] == scope
            or z.get(scope) == 1
        ]
        if len(sub) != n:
            raise ValueError("Wrong count for " + scope)
        for name in ("program", "declared"):
            a = [z["scores"][name] for z in sub]
            v = {k: sum(x[k] for x in a) for k in FIELDS}
            for k in ("iou_ppm", "f1_ppm"):
                v[k] = round(v[k] / n)
            v["peak_um"] = max(x["peak_um"] for x in a)
            scores.append(dict(scope=scope, method=name, n=n, **v))
        diff = np.array(
            [
                [
                    z["scores"]["declared"][k] - z["scores"]["program"][k]
                    for k in METRICS
                ]
                for z in sub
            ]
        )
        if scope in ("all", "complete"):
            stats = cluster(
                [z["group"] for z in sub],
                diff.astype(float) * np.array([1, 1, 1, 1, 1e-6, 1e-6]),
            )
            for k, x, ci in zip(METRICS, diff.T, stats, strict=True):
                # These integer counts have no meaning for fractional IoU or F1.
                for field in ("max_gain", "min_gain", "leave_min", "leave_max"):
                    ci.pop(field)
                pairs.append(
                    dict(
                        scope=scope,
                        metric=k,
                        increased=int(sum(x > 0)),
                        decreased=int(sum(x < 0)),
                        **ci,
                    )
                )
        details = [z["detail"] for z in sub]
        changed = [
            z["scores"]["declared"]["joint"] - z["detail"]["attached"] for z in sub
        ]
        feasible = [
            d
            for d in details
            if d.get("radius") is not None and d["radius"] <= 10.00001
        ]
        causes.append(
            dict(
                scope=scope,
                n=n,
                attached=sum(d["attached"] for d in details),
                attach_gain=sum(
                    d["attached"] - z["scores"]["program"]["joint"]
                    for d, z in zip(details, sub, strict=True)
                ),
                solve_gain=changed.count(1),
                solve_loss=changed.count(-1),
                screen=len(feasible),
                screen_failed=sum(d["reason"] != "passed" for d in feasible),
                **{
                    k: sum(d["reason"] == k for d in details)
                    for k in (*FAILS, "incomplete")
                },
            )
        )
    return {
        "projection_scores.csv": scores,
        "projection_causes.csv": causes,
        "projection_pairs.csv": pairs,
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
    if not any(r["stratum"] != "incomplete" for r in result):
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
