"""Independently rematch and verify accepted proposals on the two-head continuum."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort, displacement
from score_stitch_program import parse_output

from experiments.structure import check_visual_seam_votes as check
from experiments.structure import condition_vertices as model
from sewable.gen.stitch_program import compact, expand

g = check.g
base = g.base
s = g.sp
STUDY = model.STUDY + "/grade"
DRAW = "379f464ff4c8474abc196f79f9f22837b4a638ec4f652b4ece98b67fc1250e23"
METHODS = model.ARMS
METRICS = (
    "joint",
    "within",
    "verified",
    "t2",
    "t1_fail",
    "complete",
    "full_rule",
    "self_pass",
)
PAIRS = (
    [(m, "BP") for m in METHODS[1:]]
    + [("PP", b) for b in ("MP", "EP")]
    + [("JJ", b) for b in ("PP", "PJ", "JP", "FF", "BJ")]
)
REASONS = (
    "original",
    "kept",
    "rejection",
    "outside",
    "optimizer",
    "decode",
    "cut",
    "residual",
    "solver_failed",
    "relation_rejected",
    "ok",
)
old = g.old


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "source": model.protocol(features, paired),
        "draw": DRAW,
        "baseline": check.FULL,
        "checker": g.protocol(features, paired, refs),
    }


def grade(obj, commands, solution, ref, origin):
    truth = old.reference(ref)
    target = old.expected(*truth)
    exact = int(
        old.contour_key(*old.structure(obj))
        == old.contour_key(*old.structure(json.loads(ref["geometry_text"])))
    )
    start, tr, p = old.initial({"status": "ok", "geometry": obj}, *truth, None)
    trace = old.as_trace(tr)
    ctx = old.mapping_of(p, ref, trace)
    z, q, detail = old.geometry(p, ctx, trace, start, old.failures(p), solution, exact)
    score = old.program(
        q, z, expand(obj, commands), target, obj["stitches"], trace, exact
    )
    if not score["self_pass"] or score["t1_fail"] or score["peak_um"] > 10000:
        raise ValueError("Uncertified proposal")
    raw = displacement(origin, p)
    net = displacement(origin, q)
    if net > raw + 10.00002:
        raise ValueError("Motion accounting drift")
    return (
        {k: score[k] for k in g.original.FIELDS},
        raw,
        net,
        {"initial": tr, "final": detail},
    )


def outcomes(score, reason, raw, net, baseline):
    if reason not in REASONS:
        raise ValueError("Unknown status")
    accepted = reason == "ok"
    if accepted and baseline["self_pass"]:
        raise ValueError("Broken guard")
    return {
        **score,
        **{"proposal_" + k: int(reason == k) for k in REASONS},
        "raw_um": round(1000 * raw),
        "total_um": round(1000 * net),
        "within": score["joint"] if net <= 10.00001 else baseline["joint"],
        "above_cap": int(net > 10.00001),
        "unmatched": int(accepted and not score["complete"]),
        "wrong": int(accepted and score["complete"] and not score["full_rule"]),
        "geometry_fail": int(
            accepted and score["complete"] and score["full_rule"] and not score["joint"]
        ),
        "rescued": int(accepted and score["joint"]),
    }


def rows(features, root, paired, refs, ids):
    src = model.sources(features, root, paired)
    paths = []
    for name, h, stamp in (
        (model.STUDY, DRAW, model.protocol(features, paired)),
        (g.STUDY, check.FULL, g.protocol(features, paired, refs)),
        (s.STUDY, g.DRAW, s.protocol(features, paired)),
    ):
        v = s.verify(root / name, h)
        if read(v[0] / "protocol.json") != stamp:
            raise ValueError("Source drift")
        paths.append(v)
    truth = cohort(paired, refs)
    for i in ids:
        rec, history, solved = [checked(*v, i) for v in paths]
        entries, head, codes, files = model.case(src, i)
        key = f"case_{i:03d}.json"
        if (
            rec["input"] != files
            or not head == rec["head"] == history["head"] == solved["head"]
            or history["input"] != paths[2][1][key]
            or solved["input"][2] != files[0]
        ):
            raise ValueError("Broken pairing")
        before = {k: history["scores"]["program"][k] for k in g.original.FIELDS}
        if (
            bool(before["self_pass"]) != (rec["status"] == "kept")
            or before["peak_um"] > 10000
        ):
            raise ValueError("Wrong baseline")
        objects = [x["drawing"].get("geometry") for x in entries]
        origin = parse_output(compact(objects[head]), "geometry")[0]
        scores = {}
        proof = {}
        known = {}
        for arm in METHODS:
            reason = rec["status"]
            score, raw, net = before, 0.0, before["peak_um"] / 1000
            if reason == "tried":
                trial = rec["trials"][arm]
                owner = trial.get("owner", arm)
                trial = rec["trials"][owner]
                reason = trial["reason"]
                if reason == "ok":
                    x, y = arm
                    obj = rec["drawings"][x]
                    if (
                        obj != rec["drawings"][owner[0]]
                        or codes[y] != codes[owner[1]]
                        or obj
                        != (
                            objects[head]
                            if x == "B"
                            else model.combine(objects, rec["weights"][x])
                        )
                    ):
                        raise ValueError("Proposal drift")
                    if owner not in known:
                        a, b, c, d = grade(
                            obj, codes[y], trial["solution"], truth[i - 1], origin
                        )
                        known[owner] = (a, b, c)
                        proof[owner] = d
                    score, raw, net = known[owner]
            scores[arm] = outcomes(score, reason, raw, net, before)
        yield {
            "rank": i,
            "input": [v[1][key] for v in paths],
            "proof": proof,
            "scores": scores,
            **{k: history[k] for k in ("group", "novel", "unseen")},
        }


def decision(summary):
    d = {r["method"]: r for r in summary if r["support"] == "all"}
    b = d["BP"]

    def safe(m):
        return d[m]["t1_fail"] <= b["t1_fail"] and all(
            d[m][t] >= b[t] - 2000 * b["n"] for t in ("iou_ppm", "f1_ppm")
        )

    def beats(m, others):
        return all(d[m]["joint"] > d[t]["joint"] for t in others)

    return {
        "primary": int(
            safe("PP")
            and d["PP"]["joint"] >= b["joint"] + 5
            and beats("PP", ("MP", "EP"))
        ),
        "joint_advantage": int(
            safe("JJ") and beats("JJ", ("PP", "PJ", "JP", "FF", "BJ"))
        ),
        "any_five": int(
            max(d[m]["joint"] for m in ("PP", "PJ", "JP", "JJ", "FP", "FF"))
            >= b["joint"] + 5
        ),
    }


def tables(result):
    scores = []
    pairs = []
    for tag, n in g.TAGS.items():
        rows = [r for r in result if tag == "all" or r[tag]]
        if len(rows) != n:
            raise ValueError("Different denominator")
        for m in METHODS:
            v = [r["scores"][m] for r in rows]
            scores.append(
                {
                    "support": tag,
                    "method": m,
                    "n": n,
                    **{k: sum(x[k] for x in v) for k in v[0]},
                    **{
                        "max_" + k: max(x[k] for x in v)
                        for k in ("raw_um", "peak_um", "total_um")
                    },
                }
            )
        for m, b in PAIRS:
            delta = np.array(
                [[r["scores"][m][k] - r["scores"][b][k] for k in METRICS] for r in rows]
            )
            ci = cluster([r["group"] for r in rows], delta)
            for key, x, stats in zip(METRICS, delta.T, ci, strict=True):
                pairs.append(
                    {
                        "support": tag,
                        "method": m,
                        "control": b,
                        "metric": key,
                        "net": int(x.sum()),
                        "rise": int(sum(x > 0)),
                        "fall": int(sum(x < 0)),
                        **{
                            k: stats[k]
                            for k in (
                                "groups",
                                "positive",
                                "negative",
                                "lo_ppm",
                                "hi_ppm",
                                "delta_ppm",
                            )
                        },
                    }
                )
    return {
        "condition_vertices.csv": scores,
        "condition_vertices_pairs.csv": pairs,
        "condition_vertices_gate.csv": [decision(scores)],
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
        if i % 50 == 0:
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
