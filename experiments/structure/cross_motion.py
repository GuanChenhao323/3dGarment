"""Audit residual failures of the original image policies. Reference access throughout."""

import argparse
import json
from collections import Counter
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature
from shared_endpoint_bound import worst

from experiments.structure import grade_cross_reader as old
from experiments.structure import grade_height_curves as curves
from experiments.structure import independent_controls as solver
from experiments.structure import mobile_bounds as bounds
from experiments.structure.audit_crossed_transitions import outcome
from sewable.gen.stitch_program import compact, expand

STUDY = "cross_motion"
SPEC = Path("docs/cross-motion.md")
ARCHIVES = {
    old.STUDY: "a90831e739cac367929d1e66ee0fdac8072d20b8047192871213e27302b88562",
    old.attach.STUDY: "e12cb95019ffed769f4c89107be5d714f66ba73b247db7991eb3bac536c87c73",
    old.execute.STUDY: "9338e6e4888388ba614f7ea697a7cfe88de44b9e6dc31ac95ab56e5dabcfe684",
    curves.draw.STUDY: "6d7e3e07ebf61de5016512f279806857b9ad012a6f789d37f90fe5b2c7332197",
    curves.STUDY: "c8158f079f9fa1e723e4a6fcb8c685937c0a8098e968200fc3364c515f412faf",
    **old.attach.ARCHIVES,
}
EXCLUDED = {"isolated", "coupled"}
MODES = ("issued", "reference", "both")


def retry(p, q, ops, allowed):
    steps = []
    for _ in range(5):
        try:
            u = solver.step(p, ops, True, q)
        except ArithmeticError:
            return {"status": "unknown", "steps": steps}
        q = solver.transform(p, u, True)
        err = worst(q, ops)
        steps.append({"motion": u, "error": err})
        if err <= 3:
            return {"status": solver.admissible(p, q, allowed), "steps": steps}
    return {"status": "iterations", "steps": steps}


def investigate(entry, trace, base, ref, sol, rules, prior, cache):
    obj = entry["drawing"]["geometry"]
    p = old.attach.parse_output(compact(obj), "geometry")[0]
    q = old.attach.restore(p, sol)
    ops = expand(obj, rules)
    oracle = trace["oracle"]
    both = ops + oracle
    lists = dict(zip(MODES, (ops, oracle, both), strict=True))
    orig = base["image"]
    if (
        len(ops) != len(oracle)
        or not orig["full_rule"]
        or sum(solver.residual(q, o) > 3 for o in oracle) != orig["over"]
        or int(worst(q, ops) <= 3) != orig["self_pass"]
    ):
        raise ValueError("Unreproducible residual")
    key = compact([obj, ops, oracle])
    same = key in cache
    if not same:
        cache[key] = {k: bounds.diagnose(p, v) for k, v in lists.items()}
    tests = cache[key]
    for k in ("issued", "reference"):
        if tests[k]["state"] in EXCLUDED and tests["both"]["state"] not in EXCLUDED:
            raise ValueError("Lost exclusion")
    ctx = old.audit.mapping_of(p, ref, trace)
    truth = old.audit.expected(*old.audit.reference(ref))
    exact = old.past.prior.levels(
        old.audit.structure(obj), old.audit.structure(json.loads(ref["geometry_text"]))
    )["exact"]
    checks = {}
    found = []

    def verify(label, candidate):
        if candidate is None:
            return
        errors = {k: worst(candidate, v) for k, v in lists.items()}
        for k, err in errors.items():
            if tests[k].get("bound", 0) > err + 1e-5:
                raise ValueError("Dual contradicted by witness")
        if errors["both"] > 3:
            return
        z, detail = curves.previous.score(
            p, candidate, trace, ctx, base["raw"], exact, ops, truth, obj
        )
        if not z["self_pass"] or z["over"]:
            raise ValueError("Invalid witness")
        checks[label] = {"errors": errors, "score": z, "detail": detail}
        found.append(label)

    if prior is not None:
        tr, grade = prior
        if expand(obj, entry["rules"]["height_predicted"]) != ops:
            raise ValueError("Changed Height commands")
        v = tr["trials"]["predicted"]
        for m in curves.draw.METHODS:
            saved = grade["scores"][m + "_predicted"]
            if v["status"] == "tried":
                trial = v[m]
                candidate, _ = curves.replay(p, q, ops, trial, m == "flex")
                verify(m, candidate)
            if bool(saved["joint"]) != bool(
                checks.get(m, {}).get("score", {}).get("joint")
            ):
                raise ValueError("Lost historical joint witness")
    prior_hit = bool(found)
    trials = {}
    excluded = tests["both"]["state"] in EXCLUDED
    if not excluded and not prior_hit:
        allowed = solver.failures(p) & solver.failures(q)
        for label, start in (("raw", p), ("projected", q)):
            trial = trials[label] = retry(p, start, both, allowed)
            candidate, _ = curves.replay(p, q, both, trial, True)
            verify(label, candidate)
            if found:
                break
    return {
        "proof": tests,
        "repeat": same,
        "prior": prior_hit,
        "trials": trials,
        "checks": checks,
        "joint_witness": any(v["score"]["joint"] for v in checks.values()),
        "class": tests["both"]["state"]
        if excluded
        else "witness"
        if found
        else "unresolved",
    }


def evaluate(items, sig, ref):
    hist, _attached, solved, tr, grade, *rest = items
    if (
        hist["input"]
        != {
            k: sig[k]
            for k in (old.attach.STUDY, old.execute.STUDY, *old.attach.ARCHIVES)
        }
        or any(
            x["input"]["draw_height_programs"] != sig["draw_height_programs"]
            for x in (tr, grade)
        )
        or grade["input"][curves.draw.STUDY] != sig[curves.draw.STUDY]
    ):
        raise ValueError("Archive drift")
    group = {k: hist[k] for k in ("group", "unseen", "novel")}
    labels = {a: outcome(hist["scores"][a]["image"]) for a in old.stats.LAYOUTS}
    records = {}
    if "residual" in labels.values():
        details, tag = old.attach.unpack(rest, sig)
        if tag != group:
            raise ValueError("Changed support")
        cache = {}
        for arm in old.stats.LAYOUTS:
            if labels[arm] != "residual":
                continue
            entry, trace, _, rules = details[arm]
            proj = solved["outputs"][arm]
            if rules != proj["rules"]:
                raise ValueError("Changed policies")
            prior = (tr, grade) if arm == "height" else None
            records[arm] = investigate(
                entry,
                trace,
                hist["scores"][arm],
                ref,
                proj["solutions"]["image"],
                rules["image"],
                prior,
                cache,
            )
    return {**group, "labels": labels, "records": records}


def tables(rows):
    outcomes = []
    effects = []
    overlap = []
    for group, n in old.stats.SUPPORT.items():
        subset = [r for r in rows if group == "all" or r[group]]
        if len(subset) != n:
            raise ValueError("Changed cohort")
        joint = [r["records"] for r in subset if r["records"]]
        overlap.append(
            {
                "group": group,
                "n": n,
                "either": len(joint),
                "both": sum(len(d) == 2 for d in joint),
                "repeat": sum(t["repeat"] for d in joint for t in d.values()),
                "excluded_either": sum(
                    any(t["class"] in EXCLUDED for t in d.values()) for d in joint
                ),
                "joint_either": sum(
                    any(t["joint_witness"] for t in d.values()) for d in joint
                ),
            }
        )
        for arm in old.stats.LAYOUTS:
            c = Counter(r["labels"][arm] for r in subset)
            seq = [d[arm] for d in joint if arm in d]
            b = Counter(t["class"] for t in seq)
            rec = {
                "group": group,
                "layout": arm,
                "n": n,
                **{k: c[k] for k in ("partial", "command", "cut", "residual", "joint")},
                **{k: b[k] for k in ("isolated", "coupled", "witness", "unresolved")},
                "prior": sum(t["prior"] for t in seq),
                "joint_witness": sum(t["joint_witness"] for t in seq),
            }
            if (
                sum(c[k] for k in ("partial", "command", "cut", "residual", "joint"))
                != n
                or len(seq) != c["residual"]
            ):
                raise ValueError("Wrong failure partition")
            outcomes.append(rec)
            for k in MODES:
                v = Counter(t["proof"][k]["state"] for t in seq)
                effects.append(
                    {
                        "group": group,
                        "layout": arm,
                        "list": k,
                        "n": len(seq),
                        **{j: v[j] for j in ("isolated", "coupled", "open", "unknown")},
                        "only_union": sum(
                            t["proof"]["both"]["state"] in EXCLUDED
                            and all(
                                t["proof"][j]["state"] not in EXCLUDED
                                for j in MODES[:2]
                            )
                            for t in seq
                        )
                        if k == "both"
                        else 0,
                    }
                )
    return {
        "cross_motion.csv": outcomes,
        "cross_motion_lists.csv": effects,
        "cross_motion_overlap.csv": overlap,
    }


def run(root, paired, refs, full, published):
    cfg = old.attach.protocol(root, paired, refs)
    parent = read(root / old.STUDY / "protocol.json")
    if any(parent[k] != cfg[k] for k in ("paired", "refs")):
        raise ValueError("Different references")
    tag = {
        "archives": ARCHIVES,
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "modules": [
            digest(Path(m.__file__))
            for m in (old, old.attach, curves, curves.previous, solver, bounds)
        ],
        "helpers": signature(
            (
                "grade_neutral_joint",
                "shared_endpoint_bound",
                "shared_lengths",
                "run_free_boundary",
                "score_rule_recovery",
                "solve_local_seam_graph",
            )
        ),
    }
    if full:
        old.store.old.base.check(root / STUDY, "first")
    pop = old.store.old.cohort(paired, refs)
    old.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
