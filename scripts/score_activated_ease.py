"""Test the edited seam against the independent upper limit on the original assignment."""

import argparse
from pathlib import Path

import numpy as np
from activate_draft_ease import MODES, POLICIES, equation, prepare, requested, restore
from bound_paired_assignments import LOOK
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from guard_cut_geometry import failures
from paired_controls import references
from predict_stitch_program import digest, record_json
from score_joint_runs import effect
from score_stitch_program import matched_ops, reference
from seam_fragments import signature
from select_by_draft import predictions
from solve_local_seam_graph import residual
from summarize_visual_mates import interval

from sewable.eval.sewability import intent_transfer

FIELDS = (
    "selected",
    "matched",
    "eligible",
    "complete",
    "abstained",
    "failed",
    "executed",
    "moved",
    "own",
    "right_side",
    "reached",
    "own_miss",
    "new",
    "repaired",
    "cut_failure",
    "whole",
)
TAGS = ("all", "selected", "eligible", "outside", "gains")


def cohort_tag(scores):
    def success(k):
        return scores["geometry_" + k]["full_rule"]

    if not success("mixed"):
        return "none"
    bits = (1 - success("reader")) + 2 * (1 - success("procedure"))
    return ("none", "reader", "procedure", "both")[bits]


def check_case(text, project, edit, ref, old):
    status, src = prepare(text, project["drawings"]["geometry"])
    if edit["status"] != status:
        raise ValueError("Different parent eligibility")
    if status != "selected":
        return None
    raw, p, programs, j = src
    if edit["index"] != j:
        raise ValueError("Target drift")
    mapping, info = intent_transfer(raw, *ref)
    if info["per_stitch"] != old["proof"]["geometry"]["initial"] or info["n_declared"]:
        raise ValueError("Wrong transfer")
    ops = matched_ops(mapping)
    truth = {pair(*o[1:3]): o for o in ops}
    if len(truth) != len(ops) or len(ops) != info["n_gt_match"]:
        raise ValueError("Wrong reference")
    k = pair(*programs["mixed"][j][1:3])
    return p, programs, j, truth, k, len(ref[0].stitches)


def drawing(p, programs, j, m, edit):
    ops = requested(programs, j, m)
    if m == "parent":
        return p, ops
    step = edit["steps"][m]
    if (ops is None) != (step["status"] == "abstain"):
        raise ValueError("Abstention drift")
    if step["status"] not in ("ok", "abstain", "failed"):
        raise ValueError("Wrong step")
    return (restore(p, step) if step["status"] == "ok" else None), ops


def limit_hit(q, op, ref):
    hit = int(residual(q, equation([ref], 0)[0]) <= 3)
    if op is None:
        return 0, 0, hit, 0
    side = int(tuple(op[1]) == tuple(ref[1]))
    own = int(residual(q, equation([op], 0)[0]) <= 3)
    return own, side, side * hit, own * (1 - side * hit)


def measure(src, edit, gain):
    rows = {k: dict.fromkeys(FIELDS, 0) for k in MODES}
    tags = ["all"]
    if gain != "none":
        tags.append("gains")
    if src is None:
        return rows, tags
    p, programs, j, truth, k, count = src
    tags.append("selected")
    ref = truth.get(k)
    eligible = int(ref is not None and ref[0] == "ease")
    complete = int(0 < len(truth) == len(p.stitches) == count)
    if eligible:
        tags.append("eligible")
        if residual(p, equation([ref], 0)[0]) > 3:
            tags.append("outside")

    def bad(q):
        return {a for a, o in truth.items() if a != k and residual(q, o) > 3}

    before = bad(p)
    cuts = {}
    for m, r in rows.items():
        q, ops = drawing(p, programs, j, m, edit)
        r.update(
            selected=1,
            matched=int(ref is not None),
            eligible=eligible,
            complete=complete,
        )
        if q is None:
            r["abstained" if ops is None else "failed"] = 1
            continue
        step = edit["steps"].get(m, {})
        r.update(executed=1, moved=int(step.get("motion", 0) > 1e-7))
        after = bad(q)
        r.update(new=len(after - before), repaired=len(before - after))
        z = tuple(v.vertices.tobytes() for v in q.panels.values())
        if z not in cuts:
            cuts[z] = int(bool(failures(q)))
        r["cut_failure"] = cuts[z]
        if eligible:
            own, side, hit, miss = limit_hit(q, ops[j] if m in POLICIES else None, ref)
            r.update(
                own=own,
                right_side=side,
                reached=hit,
                own_miss=miss,
                whole=int(complete and hit and not after and not cuts[z]),
            )
    return rows, tags


def tables(rows):
    scores = []
    pairs = []
    for tag in TAGS:
        g = [r["results"] for r in rows if tag in r["tags"]]
        if not g:
            continue
        for k in MODES:
            scores.append(
                dict(
                    support=tag,
                    method=k,
                    n=len(g),
                    **{f: sum(r[k][f] for r in g) for f in FIELDS},
                )
            )
            if k != "mixed":
                delta = np.array(
                    [[r["mixed"][f] - r[k][f] for f in ("reached", "whole")] for r in g]
                )
                for f, x, ci in zip(
                    ("reached", "whole"), delta.T, interval(delta), strict=True
                ):
                    pairs.append(effect(tag, "mixed", k, f, x, ci))
    return {"scores.csv": scores, "pairs.csv": pairs}


def sources(head, lookup, refs):
    roots = {
        "project": (head / "project", "solve_draft_amounts"),
        "mix": (head / "mix_grade", "grade_draft_amounts"),
        "edit": (head / "edit", "activate_draft_ease"),
        "old": (lookup, "grade_stitch_addresses"),
    }
    proof = {k: digest(p / "all/done.json") for k, (p, _) in roots.items()}
    meta = {}
    files = {}
    for k, (p, script) in roots.items():
        meta[k], f = inputs(p, "all", script)
        files[k] = (p, f)
    if (
        proof["old"] != LOOK
        or meta["old"]["refs"] != digest(refs)
        or meta["mix"]["mix"] != meta["project"]["mix"]
        or meta["edit"]["project"] != proof["project"]
    ):
        raise ValueError("Inconsistent study")
    return proof, files


def load_case(files, i):
    name = f"case_{i:03d}.json"
    block = {k: checked(*v, i) for k, v in files.items()}
    if (
        block["project"]["input"] != block["mix"]["input"]
        or block["edit"]["input"] != files["project"][1][name]
    ):
        raise ValueError("Different drawings")
    return block


def run(validation, refs, lookup, head, first):
    part = "first" if first else "all"
    out = head / "edit_grade"
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Home only")
    proof, files = sources(head, lookup, refs)
    data, text = predictions(validation)
    cases = data["cases"][112 : 120 if first else 500]
    truth = references(cases, "val", refs)
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": proof,
            "helpers": signature(
                (
                    "solve_draft_amounts",
                    "grade_draft_amounts",
                    "activate_draft_ease",
                    "paired_controls",
                    "select_by_draft",
                    "guard_cut_geometry",
                    "score_stitch_program",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "score_activated_ease")[1]
    rows = []
    saved = {}
    for case in cases:
        i = case["rank"]
        name = f"case_{i:03d}.json"
        x = load_case(files, i)
        src = check_case(
            text["geometry"][i - 1],
            x["project"],
            x["edit"],
            reference(truth[case["garment_id"]]),
            x["old"],
        )
        gain = cohort_tag(x["mix"]["results"])
        results, tags = measure(src, x["edit"], gain)
        obj = {
            "rank": i,
            "source": h,
            "input": files["edit"][1][name],
            "group": gain,
            "tags": tags,
            "results": results,
        }
        if pilot and i <= 120 and checked(out, pilot, i) != obj:
            raise ValueError("Pilot drift")
        record_json(out / name, obj)
        rows.append(obj)
        saved[name] = digest(out / name)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, part, saved, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "refs", "lookup", "head"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
