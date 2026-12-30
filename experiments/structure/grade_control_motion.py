"""Independent checks of sealed Flexible and Similarity outputs with fixed fallback."""

import argparse
from pathlib import Path

from free_boundary_lengths import restore
from predict_stitch_program import digest, read
from run_free_boundary import KEYS
from seam_fragments import signature

from experiments.structure import draw_control_motion as model
from experiments.structure import grade_graph_proposals as compare
from experiments.structure import grade_simultaneous_transfer as prior
from sewable.gen.stitch_program import expand

store = model.store
judge = prior.audit
STUDY = "control_motion_grade"
ARCHIVES = {
    **model.ARCHIVES,
    prior.old.STUDY: prior.ARCHIVES[prior.old.STUDY],
    prior.STUDY: "a0707dda917bb04fa7a8ac1febb63f2e14f83111f3455bbb62d3dc1be28d3cde",
}
METRICS = (
    "complete",
    "full_rule",
    "self_pass",
    "t2",
    "strict",
    "verified",
    "joint",
    "t1_fail",
    "fixed",
    "harmed",
    "iou_ppm",
    "f1_ppm",
    "cd_um",
)
METHODS = ("archive", *model.METHODS)
STATES = (
    "satisfied",
    "blocked",
    "linear",
    "unknown",
    "iterations",
    "cut",
    "degenerate",
    "accepted",
)


def score(p, q, tr, ctx, start, exact, ops, target, obj):
    issues = judge.failures(q)
    if issues - judge.failures(p) or model.solver._degenerate_edges(
        q, model.solver.SolverConfig().min_edge_mm, p
    ):
        raise ValueError("New cut defect")
    before = set(tr["before"])
    bad = judge.compare(q, tr["oracle"])
    good = int(start["complete"] and not bad)
    z = dict.fromkeys(KEYS, 0)
    z.update(
        valid=1,
        complete=start["complete"],
        matched=len(tr["oracle"]),
        over=len(bad),
        fixed=len(before - bad),
        harmed=len(bad - before),
        directed=good,
        t1_fail=int(bool(issues)),
        cut_directed=int(good and not issues),
    )
    outcomes, detail = judge.grade(q, ctx, tr, z)
    z.update(
        outcomes,
        exact_verified=exact * outcomes["verified"],
        peak_um=round(1000 * judge.displacement(p, q)),
    )
    judge.check(z, start, exact)
    result = judge.program(q, z, ops, target, obj["stitches"], tr, exact)
    if result["peak_um"] > 10000 or not result["self_pass"]:
        raise ValueError("Invalid acceptance")
    return {k: result[k] for k in METRICS}, {
        "rematch": detail,
        "over": sorted(bad),
    }


def evaluate(items, sig, ref):
    pred, draw, old, transfer = items
    key = "boundary_geometry"
    if (
        any(r["input"][key] != sig[key] for r in (pred, old, transfer))
        or transfer["input"][prior.old.STUDY] != sig[prior.old.STUDY]
    ):
        raise ValueError("Different drawing")
    proof = {}
    scores = {}
    states = {}
    ctx = None
    obj = draw["drawing"]["geometry"]
    exact = old["exact"]["joint"]
    for arm in model.ARMS:
        original = old["scores"]["joint_" + arm]
        trial = pred["trials"][arm]
        if bool(original["self_pass"]) != (trial["status"] == "satisfied"):
            raise ValueError("Changed satisfaction")
        base = {k: original[k] for k in METRICS}
        scores[arm] = {"archive": base}
        states[arm] = {}
        for method in model.METHODS:
            part = trial[method] if trial["status"] == "tried" else trial
            state = part["status"]
            if state not in STATES:
                raise ValueError("Unrecorded outcome")
            states[arm][method] = state
            if state != "accepted":
                scores[arm][method] = base
                continue
            if ctx is None:
                gt = judge.reference(ref)
                start, trace, p = judge.initial(draw["drawing"], *gt, None)
                tr = judge.as_trace(trace)
                ctx = judge.mapping_of(p, ref, tr)
                target = judge.expected(*gt)
                if any(
                    start[f] != old["scores"]["joint_raw"][f]
                    for f in ("matched", "complete", "over", "iou_ppm", "f1_ppm")
                ):
                    raise ValueError("Initial correspondence changed")
                proof["initial"] = trace
            archived = restore(p, **draw["solutions"][arm]["step"])
            ops = expand(obj, draw["rules"][arm])
            q = model.solver.apply(p, part["steps"][-1]["motion"])
            if judge.failures(q) - judge.failures(archived):
                raise ValueError("Regression in cut")
            result, proof[arm + "_" + method] = score(
                p, q, tr, ctx, start, exact, ops, target, obj
            )
            if (
                result["full_rule"] != base["full_rule"]
                or result["complete"] != base["complete"]
            ):
                raise ValueError("Changed command or matching")
            scores[arm][method] = result
    return {
        **{k: old[k] for k in ("group", "novel", "unseen")},
        "focus": bool(transfer["scores"]["aligned_sewn"]["own_fail"]),
        "scores": scores,
        "states": states,
        "proof": proof,
    }


def tables(rows):
    out = {}
    states = []
    pairs = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42), ("focus", 27)):
        sub = [r for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Population drift")
        for arm in model.ARMS:
            for method in METHODS:
                items = [r["scores"][arm][method] for r in sub]
                meta = {"group": group, "arm": arm, "method": method, "n": n}
                values = {k: sum(r[k] for r in items) for k in METRICS}
                for k in ("iou_ppm", "f1_ppm", "cd_um"):
                    values[k + "_sum"] = values[k]
                    values[k] = round(values[k] / n)
                out[group, arm, method] = {**meta, **values}
                if method != "archive":
                    trials = [r["states"][arm][method] for r in sub]
                    states.append(
                        {
                            **meta,
                            **{k: trials.count(k) for k in STATES},
                            "eligible_complete": sum(
                                s not in ("satisfied", "blocked")
                                and bool(v["complete"])
                                for s, v in zip(trials, items, strict=True)
                            ),
                        }
                    )
        if group != "focus":
            for a, b in (
                ("aligned", "archive"),
                ("aligned", "similarity"),
                ("mode", "flexible"),
                ("equal", "flexible"),
            ):
                diff = [
                    [
                        r["scores"]["aligned"]["flexible"][k] - r["scores"][a][b][k]
                        for k in METRICS
                    ]
                    for r in sub
                ]
                pairs.extend(
                    {"group": group, "arm": a, "method": b, **r}
                    for r in compare.intervals(sub, METRICS, diff)
                )
    a = out["all", "aligned", "flexible"]
    base = out["all", "aligned", "archive"]

    def check(k):
        return a[k + "_sum"] >= base[k + "_sum"] - 2000 * 500

    gate = {
        "five": int(a["joint"] >= base["joint"] + 5),
        "similarity": int(a["joint"] > out["all", "aligned", "similarity"]["joint"]),
        "cut": int(a["t1_fail"] <= base["t1_fail"]),
        "novel": int(
            out["novel", "aligned", "flexible"]["joint"]
            >= out["novel", "aligned", "archive"]["joint"]
        ),
        "iou": int(check("iou_ppm")),
        "f1": int(check("f1_ppm")),
    }
    clear = (
        next(
            r["lo"]
            for r in pairs
            if r["group"] == "all"
            and r["metric"] == "joint"
            and r["method"] == "similarity"
        )
        > 0
    )
    eligible = next(
        r["eligible_complete"]
        for r in states
        if r["group"] == "focus" and r["arm"] == "aligned"
    )
    return {
        "control_motion_scores.csv": list(out.values()),
        "control_motion_trials.csv": states,
        "control_motion_pairs.csv": pairs,
        "control_motion_gate.csv": [
            {
                **gate,
                "adopt": int(all(gate.values())),
                "clear": int(clear),
                "eligible": eligible,
                "initial": int(eligible < 5),
            }
        ],
    }


def run(root, paired, refs, archive, full, published):
    cfg = read(root / model.STUDY / "protocol.json")
    old = read(root / prior.STUDY / "protocol.json")
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or cfg["paired"] != old["paired"]
        or old["refs"] != digest(refs)
        or cfg["code"] != digest(Path(model.__file__))
        or cfg["spec"] != digest(model.SPEC)
    ):
        raise ValueError("Different population")
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "paired": cfg["paired"],
        "refs": old["refs"],
        "archives": {model.STUDY: archive, **ARCHIVES},
        "modules": [
            digest(Path(m.__file__))
            for m in (store, prior, judge, model, model.solver, compare)
        ],
        "helpers": signature(
            (
                "run_free_boundary",
                "free_boundary_lengths",
                "score_stitch_vertex",
                "score_coupled_images",
                "score_rule_recovery",
                "guard_cut_geometry",
                "cluster_plan_rules",
                "rematch_coupled_images",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
