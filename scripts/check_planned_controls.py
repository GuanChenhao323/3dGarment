"""Independently grade lookup and fixed gather amounts without seeing the main scores."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from control_planned_rules import CONTROLS, modal
from direct_gather_mode import finish
from draw_port_stream import checked
from evaluate_planned_stitches import ARMS, FIELDS
from grade_port_stream import check
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from predict_stitch_program import digest, record_json
from run_free_boundary import assess, grade, mapping_of
from score_coupled_images import cohort, displacement
from score_rule_recovery import expected, score
from score_stitch_program import reference
from score_stitch_vertex import grade as original
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact, expand

METHODS = ("predicted", *CONTROLS)
COUNTS = ("target", "pred", "match", "side", "exact", "three")
SEAMS = ("all", "gather", "other_gather", "ease")


def hits(labels, obj, ops, trace):
    a = score(labels, obj["stitches"], ops, trace)
    z = {s + "_" + k: a[s][k] for s in SEAMS for k in COUNTS}
    z.update(
        full_rule=a["all"]["full_rule"],
        full_side=a["all"]["full_side"],
        full_exact=a["all"]["full_exact"],
        complete=a["all"]["complete"],
    )
    return z


def rejected(labels):
    from score_rule_recovery import groups

    empty = {**dict.fromkeys(FIELDS, 0), "generation_rejected": 1}
    z = {s + "_" + k: 0 for s in SEAMS for k in COUNTS}
    for kind, _, value, _ in labels.values():
        for s in groups(kind, value):
            if s in SEAMS:
                z[s + "_target"] += 1
    z.update(full_rule=0, full_side=0, full_exact=0, complete=0)
    return {
        "claims": {k: z for k in METHODS},
        "scores": {m: empty for m in CONTROLS},
        "proof": None,
        "changed": 0,
        "known": 0,
    }


def examine(ref, target, truth, labels, x, c, exact):
    d = x["drawing"]
    if d["status"] != c["status"]:
        raise ValueError("Drawing status")
    if d["status"] != "ok":
        return rejected(labels)
    obj = d["geometry"]
    if int(contour_key(*structure(obj)) == target) != exact:
        raise ValueError("Structure drift")
    base, init, p = original(d, *truth, None)
    tr = as_trace(init)
    ctx = mapping_of(p, ref, tr)
    issues = failures(p)
    codes = {**x["codes"], **c["codes"]}
    if c["codes"]["modal"] != modal(codes["predicted"]):
        raise ValueError("Wrong ablation")
    ops = {m: expand(obj, codes[m]) for m in METHODS}
    counts = {m: hits(labels, obj, ops[m], init["correspondence"]) for m in METHODS}
    for z in counts.values():
        if z["complete"] != base["complete"] or z["all_match"] != base["matched"]:
            raise ValueError("Link drift")
    for k in (
        "all_side",
        "gather_side",
        "other_gather_side",
        "full_side",
        "gather_pred",
    ):
        if counts["modal"][k] != counts["predicted"][k]:
            raise ValueError("Changed roles")
    scores = {}
    cache = {}
    proof = {"initial": init, "final": {}}
    solutions = {**x["solutions"], **c["solutions"]}
    for m in CONTROLS:
        a = c["owners"][m]
        if codes[a] != codes[m]:
            raise ValueError("Aliased commands")
        ev = solutions[a]
        key = compact(ev)
        if key not in cache:
            raw, q = assess(p, ev, tr, base, issues)
            v = {**dict.fromkeys(FIELDS, 0), **raw}
            detail = None
            if q is not None:
                post, detail = grade(q, ctx, tr, v)
                v.update(
                    post,
                    exact_verified=exact * post["verified"],
                    motion_um=round(1000 * displacement(p, q)),
                )
            check(v, base, exact)
            cache[key] = v, q, detail
        v, q, proof["final"][m] = cache[key]
        z = counts[m]
        own = int(q is not None and all(residual(q, o) <= 3 for o in ops[m]))
        scores[m] = dict(
            v,
            own=own,
            side=z["all_side"],
            correct=z["all_three"],
            gather=z["gather_target"],
            gather_side=z["gather_side"],
            gather_correct=z["gather_three"],
            full_rule=z["full_rule"],
            joint=own * z["full_rule"] * v["verified"],
        )
    return {
        "scores": scores,
        "claims": counts,
        "proof": proof,
        "known": int(c["support"] > 0),
        "changed": int(codes["modal"] != codes["predicted"]),
    }


def run(paired, refs, struct, draw, ctrl, out, first):
    part = "first" if first else "all"
    sm, sf = inputs(struct, "all", "grade_planned_stitches")
    xm, xf = inputs(draw, "all", "draw_planned_stitches")
    cm, cf = inputs(ctrl, part, "control_planned_rules")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and sm["refs"] == digest(refs)
        and sm["draw"] == xm["decoded"]
        and cm["draw"] == digest(draw / "all/done.json")
        and not sm["small"]
    ):
        raise ValueError("Inputs disagree")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "control_planned_rules",
                    "evaluate_planned_stitches",
                    "grade_port_stream",
                    "grade_stitch_vertex",
                    "run_free_boundary",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "score_stitch_vertex",
                    "score_coupled_images",
                    "rematch_coupled_images",
                    "draw_port_stream",
                    "free_boundary_lengths",
                    "guard_cut_geometry",
                )
            ),
            "paired": digest(paired / "paired.json"),
            "transfer": digest(Path("sewable/eval/sewability.py")),
            "refs": sm["refs"],
            "struct": digest(struct / "protocol.json"),
            "draw": digest(draw / "protocol.json"),
            "ctrl": digest(ctrl / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "check_planned_controls")[1]
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        name = f"case_{i:03d}.json"
        h = [xf[name], sf[name], cf[name]]
        if pilot and i <= 120:
            if checked(out, pilot, i)["input"] != h:
                raise ValueError("Pilot drift")
        else:
            s, x, c = (
                checked(root, f, i)
                for root, f in ((struct, sf), (draw, xf), (ctrl, cf))
            )
            if x["input"] != s["input"] or c["input"] != xf[name]:
                raise ValueError("Changed drawing")
            truth = reference(ref)
            labels = expected(*truth)
            target = contour_key(*structure(json.loads(ref["geometry_text"])))
            results = {}
            for a in ARMS:
                v = s["results"]["greedy"][a]
                if not x["owners"]:
                    if v["valid"]:
                        raise ValueError("Missing plan")
                    results[a] = rejected(labels)
                elif x["owners"][a] == a:
                    results[a] = examine(
                        ref,
                        target,
                        truth,
                        labels,
                        x["entries"][a],
                        c["entries"][a],
                        v["exact"],
                    )
                elif a != "program" or not x["same"]:
                    raise ValueError("Changed arm")
            r = {
                "rank": i,
                "source": stamp,
                "input": h,
                "results": results,
                "owners": x["owners"],
                "tags": s["tags"],
            }
            record_json(out / name, json.loads(compact(r)))
        files[name] = digest(out / name)
        if i % 20 == 0:
            print(i, flush=True)
    if len(files) != (8 if first else 388):
        raise ValueError("Missing references")
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "struct", "draw", "ctrl", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
