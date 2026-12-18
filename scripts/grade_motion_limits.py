"""Independently rematch corrected outputs and check both physical file conversions."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_reserved_motion import regrade, sources
from grade_stitch_vertex import as_trace
from guard_cut_geometry import failures
from motion_margin import LOCK, POLICIES, restore_checked
from paired8_transfer import convert
from plan_conditional_links import PILOT, private
from predict_motion_limits import ARMS, SPEC, STATUS, reconstruct
from predict_stitch_program import digest, record_json
from reserve_motion import safe
from run_free_boundary import mapping_of
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact

GRADES = "3c162eaa8546c58004bbfb1892317cd85e67fdaa98d482fe0d42a32b4a06f984"
STAGES = ("dxf", "mesh")
KINDS = ("direct", *POLICIES)


def retain(s, proof):
    if bool(s["verified"]) != (set(proof) == set(STAGES)) or (
        not s["verified"] and proof
    ):
        raise ValueError("Incomplete conversion record")
    ans = {}
    for stage in STAGES:
        a = proof.get(stage, {})
        ans[stage + "_valid"] = int(bool(a.get("structural")))
        ans[stage + "_pass"] = int(ans[stage + "_valid"] and not a["bad"])
        ans[stage + "_error"] = int("exception" in a)
    ans["retained"] = int(all(ans[k + "_pass"] for k in STAGES))
    ans["retained_joint"] = int(
        s["joint"] and ans["retained"] and all(not proof[k]["own_bad"] for k in STAGES)
    )
    return {**s, **ans}


def grade(out, t, g, d, b, h, plan, ref):
    obj = d["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    trace = as_trace(g["proof"]["initial"])
    ctx = None
    cache = {}
    scores = {}
    details = {}
    for m in ARMS:
        s = h["scores"][m]["direct"]
        plans = plan["plans"][m]
        scores[m] = {}
        if m in d["missing"]:
            if not s["relation_rejected"] or any(
                v["status"] != "missing" for v in plans.values()
            ):
                raise ValueError("Lost rejection")
            scores[m] = {k: retain(s, {}) for k in KINDS}
            continue
        q, ops, passed = reconstruct(p, obj, t, d, m)
        if int(passed) != s["self_pass"]:
            raise ValueError("Different analytic check")
        for k in KINDS:
            z = q
            new = s
            change = plans.get(k, {}).get("status") == "accepted"
            if k != "direct" and plans[k]["status"] not in STATUS:
                raise ValueError("Unknown decision")
            if k != "direct" and not change:
                scores[m][k] = scores[m]["direct"]
                continue
            step = plans[k]["step"] if change else None
            key = compact([t["owners"][m], step])
            if key not in cache:
                report = {}
                if change:
                    z = restore_checked(p, q, step)
                    if (
                        not passed
                        or not safe(p, z, failures(p))
                        or not safe(q, z, failures(q))
                    ):
                        raise ValueError("Unsafe patch")
                    if ctx is None:
                        ctx = mapping_of(p, ref, trace)
                    new, report = regrade(
                        p,
                        z,
                        ctx,
                        trace,
                        g["scores"]["raw"],
                        b["base"]["latent"]["exact"],
                        ops,
                        expected(*ctx[:2]),
                        obj,
                    )
                    if any(
                        new[f] != s[f]
                        for f in ("full_rule", "complete", "matched", "hits")
                    ):
                        raise ValueError("Incorrect reference assignment")
                proof = (
                    {
                        stage: convert(out, z, ops, trace["oracle"], stage)
                        for stage in STAGES
                    }
                    if new["verified"]
                    else {}
                )
                tag = m + "_" + k
                details[tag] = {"conversion": proof, "rematch": report}
                cache[key] = (s, retain(new, proof), tag)
            prior, score, tag = cache[key]
            if prior != s:
                raise ValueError("Different aliases")
            scores[m][k] = {**score, "proof": tag}
    return {
        "group": h["group"],
        "novel": h["novel"],
        "scores": scores,
        "proof": details,
        "status": {
            m: {k: plan["plans"][m][k]["status"] for k in POLICIES} for m in ARMS
        },
    }


def run(root, paired, refs, first, verify):
    private(root)
    meta, src = sources(root, paired, refs)
    extra = {
        "motion_grade": "grade_reserved_motion",
        "cumulative_plan": "predict_motion_limits",
    }
    src.update({k: inputs(root / k, "all", v) for k, v in extra.items()})
    prior = inputs(root / "motion_transfer", "all", "transfer_role_motion")[1]
    plan = src["cumulative_plan"][0]
    if (
        digest(root / "motion_transfer/all/done.json") != LOCK
        or digest(root / "motion_grade/all/done.json") != GRADES
        or plan["spec"] != digest(SPEC)
        or any(meta["inputs"][k] != v for k, v in plan["inputs"].items())
        or src["motion_grade"][0]["inputs"] != meta["inputs"]
        or any(
            digest(Path("sewable") / (f + ".py")) != v
            for f, v in plan["modules"].items()
        )
    ):
        raise ValueError("Changed sources")
    meta.update(
        code=digest(Path(__file__)),
        code_name=Path(__file__).name,
        prior=LOCK,
        modules={
            **plan["modules"],
            "compile/dxf": digest(Path("sewable/compile/dxf.py")),
        },
        helpers={
            **meta["helpers"],
            **plan["helpers"],
            **signature(
                (*extra.values(), "paired8_transfer", "verify_boundary_lengths")
            ),
        },
    )
    meta["inputs"].update({k: digest(root / k / "all/done.json") for k in extra})
    out = root / "cumulative_grade"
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
        vals = [checked(root / k, v[1], i) for k, v in src.items()]
        for rec in vals[-2:]:
            if any(sig[k] != v for k, v in rec["input"].items()):
                raise ValueError("Foreign source")
        args = {
            "rank": i,
            "input": sig,
            "source": digest(out / "protocol.json"),
            "prior": name in prior,
        }
        if verify and i not in PILOT:
            row = checked(out, saved, i)
            if any(row[k] != v for k, v in args.items()):
                raise ValueError("Changed parent")
        else:
            row = json.loads(compact(dict(**args, **grade(out, *vals, truth[i - 1]))))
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
