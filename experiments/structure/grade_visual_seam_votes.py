"""Compare solved drawings, attachments, and cyclic agreement with independent labels."""

import argparse
import json
from pathlib import Path

import audit_ordered_instructions as cyclic_checker
import numpy as np
import torch
from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import evaluate_walk as base
from experiments.structure import grade_position_drawings as original
from experiments.structure import grade_projected_allowances as previous
from experiments.structure import solve_visual_seam_votes as sp
from sewable.gen.stitch_program import compact, expand

old = original.old
STUDY = sp.model.STUDY + "/grade"
DRAW = "6b0671dec261f50c993efad6cceaff58535b7f232ba558bb46ff4bbba486d80a"
METHODS = ("raw", *sp.METHODS)
FIELDS = (
    *original.FIELDS,
    "hits",
    "plain_hits",
    "ease_hits",
    "gather_hits",
    "self_bad",
    "attached",
    "satisfied",
    "moved",
    "changes",
    "changed",
)
CYCLIC = ("ordered", "kind", "direction", "full", "positions", "common")
PAIRS = [("pooled", c) for c in METHODS if c != "pooled"]
METRICS = (
    "joint",
    "verified",
    "t2",
    "full_rule",
    "t1_fail",
    "self_pass",
    "iou_ppm",
    "f1_ppm",
    "attached",
    "kind",
    "direction",
    "full",
    "common",
)
TAGS = previous.TAGS


def protocol(features, paired, refs):
    return {
        "source": sp.protocol(features, paired),
        "draw": DRAW,
        "baseline": previous.old.GRADE,
        "code": digest(Path(__file__)),
        "reference": previous.old.grade.protocol(paired, refs),
        "checker": digest(Path(old.__file__)),
        "rings": digest(Path(cyclic_checker.__file__)),
        "cyclic": digest(Path(sp.model.image.stage.__file__)),
    }


def cyclic(pred, op, target, exact):
    annotated_plan = annotated(pred, ops=op)
    a = match(rings(annotated_plan, True), target)
    b = match(rings(annotated_plan, False), exact)
    if b > a:
        raise ValueError("Stronger match with free edges")
    return dict(
        zip(
            CYCLIC,
            map(int, (a > 0, a >= 2, a >= 3, a >= 4, b > 0, b >= 4)),
            strict=True,
        )
    )


def evaluate(record, ref, exact, plan, baseline):
    d = record["drawing"]
    obj = d["geometry"]
    gold = old.structure(json.loads(ref["geometry_text"]))
    if int(old.contour_key(*old.structure(obj)) == old.contour_key(*gold)) != exact:
        raise ValueError("Lost contour")
    refpair = old.reference(ref)
    target = old.expected(*refpair)
    start, tr, p = old.initial(d, *refpair, None)
    trace = old.as_trace(tr)
    ctx = old.mapping_of(p, ref, trace)
    issues = old.failures(p)
    ops = {m: expand(obj, codes) for m, codes in record["rules"].items()}
    ops["raw"] = ops["equal"]
    sol = {
        **record["solutions"],
        "raw": {"status": "ok", "step": {"solution": {}, "factor": 0.0}},
    }
    scores = {}
    proof = {"initial": tr, "final": {}}
    known = {}

    target_seams = annotated(gold, truth=target)
    ordered, complete = rings(target_seams, True), rings(target_seams, False)
    pred = named(plan["partners"])
    mode_q = None
    for m in (*sp.METHODS, "raw"):
        key = compact(sol[m])
        if key not in known:
            z, q, detail = old.geometry(p, ctx, trace, start, issues, sol[m], exact)
            known[key] = z, q, m
            proof["final"][m] = detail
        else:
            z, q, who = known[key]
            proof["final"][m] = {"owner": who}
        result = old.program(q, z, ops[m], target, obj["stitches"], trace, exact)
        if result["peak_um"] > 10000 or result["joint"] > result["verified"]:
            raise ValueError("Budget drift")
        if m in baseline and {k: result[k] for k in original.FIELDS} != baseline[m]:
            raise ValueError("S29 mismatch")
        if m == "mode":
            mode_q = q
            mode_z = z
        codes = record["rules"]["equal" if m == "raw" else m]
        verdict = cyclic(pred, codes, ordered, complete)
        attach = old.program(
            mode_q, mode_z, ops[m], target, obj["stitches"], trace, exact
        )
        changes = sum(
            a != b for a, b in zip(codes, record["rules"]["program"], strict=True)
        )
        move = previous.moved(mode_q, q) if q is not None and result["valid"] else 0
        result.update(
            attached=attach["joint"],
            satisfied=attach["self_pass"],
            changed=int(changes > 0),
            changes=changes,
            moved=move,
        )
        scores[m] = {**{k: result[k] for k in FIELDS}, **verdict}
    if scores["raw"]["peak_um"] or scores["raw"]["over"] != start["over"]:
        raise ValueError("Raw drift")
    return scores, proof


def rows(features, root, paired, refs, ids):
    src = sp.sources(features, root, paired)
    archive = sp.verify(root / sp.STUDY, DRAW)
    if read(archive[0] / "protocol.json") != sp.protocol(features, paired):
        raise ValueError("Wrong solves")
    truth = cohort(paired, refs)
    for row in previous.old.validated(root, paired, refs):
        i = row["rank"]
        if i not in ids:
            continue
        head, entry, codes, proof, plan = sp.case(src, i)
        rec = checked(*archive, i)
        if (
            rec["input"] != proof
            or rec["head"] != head
            or row["blind"]["mode"] != head
            or row["input"] != proof[2]
        ):
            raise ValueError("Unpaired")
        solutions = sp.resolve(entry, codes, rec)
        ref = truth[i - 1]
        baseline = row["scores"][previous.old.grade.HEADS[head]]
        obj = entry["drawing"]["geometry"]
        exact = int(
            old.contour_key(*old.structure(obj))
            == old.contour_key(*old.structure(json.loads(ref["geometry_text"])))
        )
        scored, trace = evaluate(
            {**entry, "rules": codes, "solutions": solutions},
            ref,
            exact,
            plan,
            baseline,
        )
        if row["common"] != scored["program"]["common"]:
            raise ValueError("Cyclic reference drift")
        yield {
            "rank": i,
            "input": archive[1][f"case_{i:03d}.json"],
            "head": head,
            "fresh": len(rec["fresh"]),
            "scores": scored,
            "proof": trace,
            **{k: row[k] for k in ("group", "novel", "unseen")},
        }


def gate(scores, pairs):
    a = {r["method"]: r for r in scores if r["support"] == "all"}
    v = {(r["control"], r["metric"]): r for r in pairs if r["support"] == "all"}
    p = a["pooled"]
    gain = p["joint"] - a["program"]["joint"]
    return {
        "gain": gain,
        "advance": int(
            gain >= 5
            and v["program", "joint"]["lo_ppm"] > 0
            and all(
                p["joint"] > a[m]["joint"]
                for m in ("mode", "frequency", "shift", "exact")
            )
            and p["verified"] >= max(a["mode"]["verified"], a["program"]["verified"])
            and p["t1_fail"] <= a["program"]["t1_fail"]
            and all(
                v["program", k]["delta_ppm"] >= -2000 for k in ("iou_ppm", "f1_ppm")
            )
        ),
    }


def changes(group, tag):
    rows = []
    for method in sp.model.METHODS:
        v = [r["scores"] for r in group]
        a = [r[method] for r in v]
        b = [r["program"] for r in v]
        rows.append(
            {
                "support": tag,
                "method": method,
                "n": len(a),
                "attach_gain": sum(x["joint"] and not x["attached"] for x in a),
                "attach_loss": sum(x["attached"] and not x["joint"] for x in a),
                "verified_only": sum(x["verified"] and not x["joint"] for x in a),
                "commands_only": sum(x["full_rule"] and not x["verified"] for x in a),
                "both_not_self": sum(
                    x["full_rule"] and x["verified"] and not x["self_pass"] for x in a
                ),
                "gained_commands_verified": sum(
                    x["full_rule"] and not y["full_rule"] and x["verified"]
                    for x, y in zip(a, b, strict=True)
                ),
                "lost_commands_verified": sum(
                    y["full_rule"] and not x["full_rule"] and y["verified"]
                    for x, y in zip(a, b, strict=True)
                ),
                "more_hits_lost_joint": sum(
                    x["hits"] > y["hits"] and y["joint"] and not x["joint"]
                    for x, y in zip(a, b, strict=True)
                ),
            }
        )
    return rows


def tables(result):
    scores = []
    pairs = []
    switches = []
    for t, n in TAGS.items():
        group = [r for r in result if t == "all" or r[t]]
        if len(group) != n:
            raise ValueError("Denominator changed")
        switches.extend(changes(group, t))
        values = {}
        for m in METHODS:
            z = [r["scores"][m] for r in group]
            v = {k: sum(a[k] for a in z) for k in (*FIELDS, *CYCLIC)}
            v["peak_um"] = max(a["peak_um"] for a in z)
            for k in ("iou_ppm", "f1_ppm"):
                v[k] = round(v[k] / n)
            scores.append(
                {
                    "support": t,
                    "method": m,
                    "n": n,
                    "fresh": sum(r["fresh"] for r in group),
                    "direct": sum(r["head"] for r in group),
                    **v,
                }
            )
            values[m] = np.array([[a[k] for k in METRICS] for a in z])
        delta = np.hstack([values[m] - values[b] for m, b in PAIRS])
        scale = np.tile([1e6 if k.endswith("_ppm") else 1 for k in METRICS], len(PAIRS))
        ci = cluster([r["group"] for r in group], delta / scale)
        for j, (x, a) in enumerate(zip(delta.T, ci, strict=True)):
            c, d = divmod(j, len(METRICS))
            m, b = PAIRS[c]
            pairs.append(
                {
                    "support": t,
                    "method": m,
                    "control": b,
                    "metric": METRICS[d],
                    "rise": int(sum(x > 0)),
                    "fall": int(sum(x < 0)),
                    **{
                        k: a[k]
                        for k in (
                            "groups",
                            "positive",
                            "negative",
                            "leave_min",
                            "delta_ppm",
                            "lo_ppm",
                            "hi_ppm",
                        )
                    },
                }
            )

    return {
        "visual_votes.csv": scores,
        "visual_vote_pairs.csv": pairs,
        "visual_vote_changes.csv": switches,
        "visual_vote_gate.csv": [gate(scores, pairs)],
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
