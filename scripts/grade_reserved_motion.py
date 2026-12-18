"""Independently regrade changed motion candidates against the shared raw correspondence."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_neutral_joint import program
from grade_port_stream import FIELDS, check
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from reserve_motion import (
    BRANCHES,
    HOST,
    POLICIES,
    REASONS,
    SPEC,
    first_step,
    inspect,
    safe,
)
from role_capacity import EXEC
from run_free_boundary import grade, mapping_of
from score_coupled_images import cohort, displacement
from score_rule_recovery import expected
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from verify_role_draw import BASE

from sewable.gen.stitch_program import compact, expand

SOURCES = {
    "motion_trials": "reserve_motion",
    "role_execution": "verify_role_draw",
    "role_outlines": "draw_role_pool",
    "boundary_role_pool_grade": "grade_role_pool",
}


def candidate(p, rec, schedule, ops, issues):
    if schedule == "direct":
        q = restore(p, rec["trial"])
        early = 0.0
        late = displacement(p, q)
    elif schedule == "staged":
        base, press = first_step(p, rec["trial"])
        if press != rec["pressure"]:
            raise ValueError("Different curve motion")
        middle = restore(p, base)
        q = restore(middle, **rec["late"]["step"])
        early = displacement(p, middle)
        late = displacement(middle, q)
        if early > 20.00001 or late > 10.00001 or not safe(p, middle, issues):
            raise ValueError("Unsafe intermediate drawing")
    else:
        raise ValueError("Unknown schedule")
    if inspect(p, q, ops, issues, 30.0) != "accepted":
        raise ValueError("Invalid output")
    return q, {"early_um": round(1000 * early), "late_um": round(1000 * late)}


def regrade(p, q, ctx, trace, base, exact, ops, truth, obj):
    before = set(trace["before"])
    bad = {i for i, op in enumerate(trace["oracle"]) if residual(q, op) > 3}
    issues = failures(q)
    directed = int(base["complete"] and not bad)
    z = dict.fromkeys(FIELDS, 0)
    z.update(
        valid=1,
        complete=base["complete"],
        matched=len(trace["oracle"]),
        over=len(bad),
        fixed=len(before - bad),
        harmed=len(bad - before),
        directed=directed,
        t1_fail=int(bool(issues)),
        cut_directed=int(directed and not issues),
    )
    outcome, details = grade(q, ctx, trace, z)
    z.update(
        outcome,
        exact_verified=exact * outcome["verified"],
        peak_um=round(1000 * displacement(p, q)),
    )
    check(z, base, exact)
    result = program(q, z, ops, truth, obj["stitches"], trace, exact)
    if not result["self_pass"] or result["peak_um"] > 30000:
        raise ValueError("Unsafe change")
    return result, {"rematch": details, "over": sorted(bad)}


def evaluate(trial, g, d, b, ref):
    obj = d["drawing"]["geometry"]
    original = g["scores"]
    exact = b["base"]["latent"]["exact"]
    if exact != int(
        contour_key(*structure(obj))
        == contour_key(*structure(json.loads(ref["geometry_text"])))
    ):
        raise ValueError("Topology discrepancy")
    if set(trial["owners"]) != set(d["rules"]):
        raise ValueError("Lost instructions")
    base = original["raw"]
    trace = as_trace(g["proof"]["initial"])
    general = {}
    outputs = {}
    detail = {}
    p = None
    for name in POLICIES:
        z = original[name]
        outputs[name] = {"original": z}
        if name in d["missing"]:
            if not z["relation_rejected"]:
                raise ValueError("Missing rejection")
            for branch in BRANCHES:
                outputs[name][branch] = z
            general[name] = {k: "rejected" for k in BRANCHES}
            continue
        owner = trial["owners"][name]
        rec = trial["trials"][owner]
        if (
            rec["bad"] != z["self_bad"]
            or d["rules"][name] != d["rules"][owner]
            or not z["valid"]
        ):
            raise ValueError("Different self check")
        general[name] = {k: rec[k] for k in BRANCHES}
        for branch in BRANCHES:
            status = rec[branch]
            if status not in REASONS or (status == "satisfied") != bool(z["self_pass"]):
                raise ValueError("Wrong motion gate")
            if status != "accepted":
                outputs[name][branch] = z
                continue
            key = owner + "_" + branch
            if key not in detail:
                if owner != name:
                    raise ValueError("Owner after alias")
                if p is None:
                    p = parse_output(compact(obj), "geometry")[0]
                    issues = failures(p)
                    ctx = mapping_of(p, ref, trace)
                    truth = expected(*ctx[:2])
                ops = expand(obj, d["rules"][owner])
                q, shifts = candidate(p, rec, branch, ops, issues)
                new, proof = regrade(p, q, ctx, trace, base, exact, ops, truth, obj)
                detail[key] = {**proof, **shifts}
            else:
                new = outputs[owner][branch]
            if set(z) != set(new) or any(
                z[k] != new[k] for k in ("full_rule", "complete", "matched", "hits")
            ):
                raise ValueError("Changed instruction evaluation")
            outputs[name][branch] = new
    return {
        "scores": outputs,
        "status": general,
        "proof": detail,
        "group": g["group"],
        "novel": g["novel"],
    }


def sources(root, paired, refs):
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    seals = {k: digest(root / k / "all/done.json") for k in src}
    t = src["motion_trials"][0]
    g = src["role_execution"][0]
    if not (
        seals["role_execution"] == EXEC
        and seals["role_outlines"] == g["draw"] == t["host"] == HOST
        and seals["boundary_role_pool_grade"] == g["control"] == BASE
        and g["refs"] == digest(refs)
        and digest(paired / "paired.json") == src["role_outlines"][0]["paired"]
        and t["spec"] == digest(SPEC)
    ):
        raise ValueError("Wrong source")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "inputs": seals,
        "helpers": {
            **t["helpers"],
            **g["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "role_capacity",
                    "grade_neutral_joint",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "run_free_boundary",
                    "rematch_coupled_images",
                )
            ),
        },
    }
    return meta, src


def run(root, paired, refs, first, verify):
    private(root)
    meta, src = sources(root, paired, refs)
    out = root / "motion_grade"
    if verify:
        old, saved = inputs(out, "all", Path(__file__).stem)
        if old != meta:
            raise ValueError("Protocol changed")
    else:
        saved = {}
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", meta)
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    truth = cohort(paired, refs)
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: v[1][name] for k, v in src.items()}
        t, g, d, b = [checked(root / k, v[1], i) for k, v in src.items()]
        if t["input"] != sig["role_outlines"] or g["input"] != [
            sig["role_outlines"],
            sig["boundary_role_pool_grade"],
        ]:
            raise ValueError("Changed host")
        args = {"rank": i, "input": sig, "source": digest(out / "protocol.json")}
        if verify and i not in PILOT:
            row = checked(out, saved, i)
            if any(row[k] != v for k, v in args.items()):
                raise ValueError("Changed parent")
        else:
            row = json.loads(
                compact(dict(**args, **evaluate(t, g, d, b, truth[i - 1])))
            )
            if verify and row != checked(out, saved, i):
                raise ValueError("Pilot replay failed")
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Pilot changed")
        if not verify:
            record_json(out / name, row)
            saved[name] = digest(out / name)
        if i % 100 == 0:
            print(i, flush=True)
    part = "first" if first else "all"
    if not verify:
        finish(out, part, saved)
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
