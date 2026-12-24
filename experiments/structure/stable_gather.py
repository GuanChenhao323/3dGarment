"""Audit the intersection of correct requests, stable directed lengths and self-compliance."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from compare_visible_repairs import pair
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from shared_targets import request
from solve_local_seam_graph import residual

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model
from experiments.structure import grade_neutral_lookup as graded
from experiments.structure import neutral_lookup as src
from sewable.gen.stitch_program import expand

SPEC = Path("docs/stable-gather.md")
STUDY = "stable_gather"
PARENTS = {
    src.STUDY: "0a53b6eba4bae0cbddd9cec000829a19c8f8a015af25e0aaae5084966bc085a6",
    **graded.PARENTS,
    "neutral_grade": graded.audit.ARCHIVES["neutral_grade"],
}
FAMILIES = ("seam_equal", "ease", "minimum", "other")
STAGES = (
    "missing",
    "flip",
    "solve",
    "remap",
    "length",
    "role",
    "amount",
    "own",
    "passed",
)
MEASURES = ("instruction", "both", "stable", "strict")
CONTROLS = ("local", "fixed", "equal10")


def family(label):
    kind, _, value, _ = label
    return (
        kind
        if kind != "gather"
        else ("other" if abs(value - 1.1) > 1e-6 else "minimum")
    )


def metrics(row):
    first = (
        "missing"
        if not row
        else next((k for k in STAGES[1:-1] if not row[k]), "passed")
    )
    instruction = bool(row and row["amount"])
    both = bool(instruction and row["length"])
    stable = bool(row and all(row[k] for k in ("flip", "solve", "remap", "length")))
    strict = bool(stable and both and row["own"])
    if strict != (first == "passed"):
        raise ValueError("Inconsistent stage")
    return first, (instruction, both, stable, strict)


def post_for(k, ctrl, grade):
    if k in ("late", "equal10"):
        final = ctrl["proof"]["final"]
        z = final["separate" if k == "late" else "equal"]
        if "owner" in z:
            z = final[z["owner"]]
        return z
    proof = grade["proof"][k]
    if "owner" in proof:
        return post_for(proof["owner"], ctrl, grade)
    if (
        proof
        and proof["initial"]["correspondence"]
        != ctrl["proof"]["initial"]["correspondence"]
    ):
        raise ValueError("Changed initial match")
    return proof["final"] if proof else None


def observe(p, q, obj, decl, trace, post, truth, flips, scores):
    proposed = {pair(*op[1:3]): op for op in expand(obj, decl)}
    later = post["rematch"]["correspondence"] if q is not None else [None] * len(trace)
    found = {}
    own = True
    for j, (stitch, link, after) in enumerate(
        zip(p.stitches, trace, later, strict=True)
    ):
        if link["stitch"] != j or (after is not None and after["stitch"] != j):
            raise ValueError("Wrong stitch index")
        op = proposed.pop(pair(stitch.a, stitch.b))
        ok = q is not None and residual(q, op) <= 3
        own = own and ok
        if link["gt"] is None:
            continue
        key = pair(*link["gt"])
        if key in found or link["source"] != "gt_match":
            raise ValueError("Repeated or non-independent target")
        label = truth[key]
        ref = request(label, link, stitch)
        hit = agreement(label[0], label[2], label[3], op, tuple(ref[1]))
        found[key] = {
            "flip": stitch.flip == flips[key],
            "solve": q is not None,
            "remap": after is not None and after["gt"] == link["gt"],
            "length": q is not None and residual(q, ref) <= 3,
            "role": bool(hit.get("side")),
            "amount": bool(hit.get("three")),
            "own": ok,
        }
    if proposed or scores["valid"] != int(q is not None):
        raise ValueError("Projection drift")
    if q is not None:
        checks = {
            "matched": len(found),
            "self_pass": int(own and bool(p.stitches)),
            "over": sum(not v["length"] for v in found.values()),
            "nonmodal_hits": sum(
                v["amount"] and family(truth[key]) == "other"
                for key, v in found.items()
            ),
        }
        if any(scores[k] != x for k, x in checks.items()):
            raise ValueError("Scores do not replay")
    return found


def protected(up, down, stable_down, valid, cut, base_cut):
    return int(up > 0 and not down and not stable_down and valid and cut <= base_cut)


def summarize(truth, observations, scores):
    totals = {k: {f: Counter() for f in FAMILIES} for k in observations}
    changes = {k: {f: Counter() for f in FAMILIES} for k in observations if k != "late"}
    for key, label in truth.items():
        f = family(label)
        results = {}
        for k, x in observations.items():
            stage, m = metrics(x.get(key))
            count = totals[k][f]
            count["targets"] += 1
            count[stage] += 1
            count.update(dict(zip(MEASURES, map(int, m), strict=True)))
            results[k] = m
        for k, c in changes.items():
            for j, measure in enumerate(MEASURES):
                d = int(results["late"][j]) - int(results[k][j])
                if d:
                    c[f][measure + ("_gain" if d > 0 else "_loss")] += 1
    protection = {}
    for k, x in changes.items():

        def ok(a, b, up, down, local=x):
            return protected(
                local["other"]["strict_" + up],
                local["other"]["strict_" + down],
                sum(c["stable_" + down] for c in local.values()),
                scores[a]["valid"],
                scores[a]["t1_fail"],
                scores[b]["t1_fail"],
            )

        protection[k] = {
            "gain": ok("late", k, "gain", "loss"),
            "loss": ok(k, "late", "loss", "gain"),
        }
    return {"totals": totals, "changes": changes, "protected": protection}


def evaluate(items, sig, ref):
    pred, elig, prior, raw, ctrl, *extra = items
    grade = extra[0] if extra else None
    if (
        elig["input"][1:3] != sig[2:4]
        or elig["input"][4] != sig[4]
        or pred["input"][1:] != prior["input"][1:4]
        or pred["input"][1] != sig[3]
        or (grade and grade["input"] != sig[:4])
    ):
        raise ValueError("Wrong parents")
    d = raw["drawings"][raw["owners"]["joint"]]["free"]["drawing"]
    p = src.base.geometry(d)
    gt = reference(ref)
    truth = expected(*gt)
    flips = {pair(s.a, s.b): s.flip for s in gt[0].stitches}
    trace = ctrl["proof"]["initial"]["correspondence"]
    scores = {k: prior["scores"][k] for k in ("late", "equal10")}
    if grade:
        if any(s != grade["scores"][k] for k, s in scores.items()):
            raise ValueError("Changed baseline")
        scores = grade["scores"]
    views = {}
    for k, s in scores.items():
        sol = pred["solutions"][pred["owners"][k]]
        q = model.match.restore(p, **sol["step"]) if sol["status"] == "ok" else None
        post = post_for(k, ctrl, grade)
        views[k] = observe(
            p, q, d["geometry"], pred["decl"][k], trace, post, truth, flips, s
        )
    return {
        **{k: elig[k] for k in ("contour", "unseen", "novel")},
        **summarize(truth, views, scores),
    }


def tables(rows):
    counts = []
    transitions = []
    intervals = []
    decisions = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        sub = [r for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Changed ranks")
        for k in src.ARMS:
            for f in FAMILIES:
                c = {
                    v: sum(r["totals"][k][f].get(v, 0) for r in sub)
                    for v in ("targets", *STAGES, *MEASURES)
                }
                if (
                    c["targets"] != sum(c[v] for v in STAGES)
                    or c["strict"] != c["passed"]
                ):
                    raise ValueError("Failure accounting")
                counts.append({"group": group, "arm": k, "family": f, **c})
        for k in CONTROLS:
            for f in FAMILIES:
                for m in MEASURES:
                    c = [r["changes"][k][f] for r in sub]
                    a = [v.get(m + "_gain", 0) for v in c]
                    b = [v.get(m + "_loss", 0) for v in c]
                    d = [x - y for x, y in zip(a, b, strict=True)]
                    transitions.append(
                        {
                            "group": group,
                            "control": k,
                            "family": f,
                            "metric": m,
                            "gain": sum(a),
                            "loss": sum(b),
                            "more": sum(i > 0 for i in d),
                            "fewer": sum(i < 0 for i in d),
                        }
                    )
            if group != "all":
                continue
            delta = np.array(
                [
                    [
                        r["totals"]["late"][f][m] - r["totals"][k][f][m]
                        for f in FAMILIES
                        for m in MEASURES
                    ]
                    for r in sub
                ]
            )
            cols = [(f, m) for f in FAMILIES for m in MEASURES]
            for (f, m), z in zip(
                cols, cluster([r["contour"] for r in sub], delta), strict=True
            ):
                if z["groups"] != 325:
                    raise ValueError("Wrong structure groups")
                intervals.append({"control": k, "family": f, "metric": m, **z})
                if f == "other" and m == "strict":
                    gain, loss = [
                        sum(r["protected"][k][side] for r in sub)
                        for side in ("gain", "loss")
                    ]
                    decisions.append(
                        {
                            "control": k,
                            "gain": gain,
                            "loss": loss,
                            "lo_ppm": z["lo_ppm"],
                            "pass": int(gain > loss and z["lo_ppm"] > 0),
                        }
                    )
    targets = {
        c["family"]: c["targets"]
        for c in counts
        if c["group"] == "all" and c["arm"] == "late"
    }
    if sum(targets.values()) != 14266 or targets["other"] != 2463:
        raise ValueError("Wrong target inventory")
    return {
        "stable_gather_counts.csv": counts,
        "stable_gather_pairs.csv": transitions,
        "stable_gather_clusters.csv": intervals,
        "stable_gather_gate.csv": decisions,
    }


def run(root, paired, refs, published, baseline):
    old.private(root)
    if published and baseline:
        raise ValueError("Incompatible flags")
    orig = old.read(root / graded.audit.STUDY / "protocol.json")
    if orig["refs"] != old.digest(refs) or orig["paired"] != old.digest(
        paired / "paired.json"
    ):
        raise ValueError("Cohort drift")
    archives = dict(PARENTS)
    if not baseline:
        path = root / graded.STUDY
        tag = old.read(path / "protocol.json")
        if (
            tag["code"] != old.digest(Path(graded.__file__))
            or tag["spec"] != old.digest(graded.SPEC)
            or tag["refs"] != orig["refs"]
            or tag["paired"] != orig["paired"]
            or tag["archives"] != {k: PARENTS[k] for k in tuple(PARENTS)[:4]}
        ):
            raise ValueError("Different grading archive")
        archives[graded.STUDY] = old.digest(path / "all/done.json")
    arc = [(root / k, old.bind(root / k, h)) for k, h in archives.items()]
    cohort = old.cohort(paired, refs)
    if baseline:
        for i in range(1, 9):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            evaluate([old.checked(p, idx, i) for p, idx in arc], sig, cohort[i - 1])
        print("Replayed 8 paired controls")
        return
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": archives,
        "paired": orig["paired"],
        "refs": orig["refs"],
        "helpers": model.signature(
            (
                "cluster_plan_rules",
                "score_rule_recovery",
                "shared_targets",
                "solve_local_seam_graph",
                "score_stitch_program",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            z = evaluate([old.checked(p, idx, i) for p, idx in arc], sig, cohort[i - 1])
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "paired", "refs"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--published", action="store_true")
    cli.add_argument("--baseline", action="store_true")
    run(**vars(cli.parse_args()))
