"""Numerical lower and constructive upper bounds on a preselected development subset."""

import argparse
import json
from pathlib import Path

from free_boundary_lengths import restore
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from experiments.structure import grade_control_motion as old
from experiments.structure import mobile_bounds as bounds
from experiments.structure import nonlinear_motion as nl
from sewable.gen.stitch_program import expand

STUDY = "nonlinear_command_reach"
SPEC = Path("docs/nonlinear-command-reach.md")
store = old.store
judge = old.judge
ARCHIVES = {
    old.STUDY: "2411093a51bef53ec44ce88ee18f900fd63d14faf668ee43aa51ac6111f14d20",
    **old.model.ARCHIVES,
}
EXCLUDED = ("isolated", "coupled")


def status(g):
    if not g["focus"]:
        return "other"
    z = g["scores"]["aligned"]["archive"]
    if not z["complete"]:
        return "incomplete"
    if not z["full_rule"] or z["self_pass"]:
        raise ValueError("Unexpected eligibility")
    return "blocked" if g["states"]["aligned"]["flexible"] == "blocked" else "eligible"


def assess(items, sig, ref):
    g, d = items
    if g["input"]["boundary_geometry"] != sig["boundary_geometry"]:
        raise ValueError("Changed drawing")
    decision = status(g)
    if decision != "eligible":
        return {"status": decision}
    obj = d["drawing"]["geometry"]
    ops = expand(obj, d["rules"]["aligned"])
    gt = judge.reference(ref)
    start, trace, p = judge.initial(d["drawing"], *gt, None)
    tr = judge.as_trace(trace)
    archived = restore(p, **d["solutions"]["aligned"]["step"])
    if not start["complete"] or len(ops) != len(tr["oracle"]):
        raise ValueError("Missing assignment")
    lists = {"issued": ops, "both": ops + tr["oracle"]}
    limits = {k: bounds.diagnose(p, v) for k, v in lists.items()}
    for k, proof in limits.items():
        if "dual" in proof:
            bounds.replay(p, lists[k], proof)
    output = nl.solve(p, ops)
    result = None
    evidence = None
    try:
        q = nl.flex.apply(p, output["motion"])
    except ValueError as err:
        if str(err) != "Excessive chord contraction":
            raise
        step = "floor"
    else:
        allowed = judge.failures(p) & judge.failures(archived)
        step = nl.flex.valid(q, p, allowed, ops)
        if step == "accepted":
            ctx = judge.mapping_of(p, ref, tr)
            exact = old.prior.old.base.levels(
                judge.structure(obj), judge.structure(json.loads(ref["geometry_text"]))
            )["exact"]
            result, evidence = old.score(
                p, q, tr, ctx, start, exact, ops, judge.expected(*gt), obj
            )
    prior = g["scores"]["aligned"]["flexible"]
    win = int(result is not None and result["joint"])
    if (prior["joint"] or win) and any(
        pr["state"] in EXCLUDED for pr in limits.values()
    ):
        raise ValueError("Lower bound contradicts witness")
    if step == "accepted" and limits["issued"]["state"] in EXCLUDED:
        raise ValueError("Command bound contradicts witness")
    return {
        "status": decision,
        "step": step,
        "trial": output,
        "scores": result,
        "proof": evidence,
        "limits": limits,
        "before": prior["joint"],
        "after": win,
        "stage": g["states"]["aligned"]["flexible"],
        "unseen": g["unseen"],
        "novel": g["novel"],
    }


def tables(rows):
    cases = [r for r in rows if r["status"] == "eligible"]
    if len(cases) != 13 or sum(r["before"] for r in cases) != 3:
        raise ValueError("Cohort changed")
    data = []
    for mode in ("issued", "both"):
        for stage in ("all", "accepted", "linear", "iterations", "unseen", "novel"):
            sub = [
                r
                for r in cases
                if stage == "all"
                or (r[stage] if stage in ("novel", "unseen") else r["stage"] == stage)
            ]

            def excluded(r, mode=mode):
                return r["limits"][mode]["state"] in EXCLUDED

            data.append(
                {
                    "group": stage,
                    "commands": mode,
                    "n": len(sub),
                    **{
                        k: sum(r["limits"][mode]["state"] == k for r in sub)
                        for k in ("isolated", "coupled", "unknown", "open")
                    },
                    "before": sum(r["before"] for r in sub),
                    "accepted": sum(r["step"] == "accepted" for r in sub),
                    "after": sum(r["after"] for r in sub),
                    "new": sum(r["after"] and not r["before"] for r in sub),
                    "unresolved": sum(
                        not excluded(r) and not (r["before"] or r["after"]) for r in sub
                    ),
                }
            )
    cohort = {
        k: sum(r["status"] == k for r in rows)
        for k in ("other", "incomplete", "blocked", "eligible")
    }
    if list(cohort.values()) != [473, 10, 4, 13]:
        raise ValueError("Denominator drift")
    b = next(r for r in data if r["group"] == "all" and r["commands"] == "both")
    gate = "blind" if b["new"] >= 2 else "initial" if b["unresolved"] < 5 else "motion"
    return {
        "nonlinear_command_reach.csv": data,
        "nonlinear_command_gate.csv": [{**cohort, "next": gate}],
    }


def run(root, paired, refs, full, published):
    cfg = read(root / old.STUDY / "protocol.json")
    if cfg["paired"] != digest(paired / "paired.json") or cfg["refs"] != digest(refs):
        raise ValueError("Changed population")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "modules": [
            digest(Path(m.__file__)) for m in (store, nl, nl.flex, old, bounds, judge)
        ],
        "archives": ARCHIVES,
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "helpers": signature(
            (
                "shared_endpoint_bound",
                "free_boundary_lengths",
                "score_stitch_vertex",
                "score_coupled_images",
                "score_rule_recovery",
                "guard_cut_geometry",
                "shared_lengths",
            )
        ),
    }
    pop = store.old.cohort(paired, refs)
    path = root / STUDY
    if not full:
        indices = {k: store.old.bind(root / k, h) for k, h in ARCHIVES.items()}
        for i in range(1, 501):
            earlier = store.old.checked(root / old.STUDY, indices[old.STUDY], i)
            if status(earlier) == "eligible":
                items = [store.old.checked(root / k, v, i) for k, v in indices.items()]
                sig = {k: v[f"case_{i:03d}.json"] for k, v in indices.items()}
                probe = {
                    "rank": i,
                    "input": sig,
                    "output": assess(items, sig, pop[i - 1]),
                }
                if not published:
                    path.mkdir(exist_ok=True)
                    record_json(path / "probe.json", probe)
                if probe != read(path / "probe.json"):
                    raise ValueError("Probe mismatch")
                break
    if full:
        store.old.base.check(path, "first")
    probe = read(path / "probe.json")
    tag["probe"] = digest(path / "probe.json")

    def evaluate(i, items, sig):
        z = assess(items, sig, pop[i - 1])
        if i == probe["rank"] and (z != probe["output"] or sig != probe["input"]):
            raise ValueError("Eligible pilot drift")
        return z

    store.stage(root, STUDY, tag, full, published, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
