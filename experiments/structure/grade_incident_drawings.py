"""Audit generated panel tuples and separate changes in layouts from execution."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import draw_incident as draw
from experiments.structure import grade_height_programs as prior
from experiments.structure import grade_incident as control
from experiments.structure import grade_supervision as checks

old = draw.old
STUDY = "panel_tuple_outcomes"
ARMS = ("height", *draw.ARMS)
POLICIES = prior.POLICIES
BASE = "e0c8d4dbcc17e9202f98049318f3b197a9edeedefa334137fd42cc6af8472073"
COMPARISONS = (
    ("incident", "height"),
    ("incident", "repeat"),
    ("incident", "address"),
    ("address", "height"),
    ("repeat", "height"),
)


def evaluate(items, sig, ref):
    new, source, grade, previous, baseline, neutral, original, regional = items
    if (
        new["input"][draw.plans.STUDY] != sig[draw.plans.STUDY]
        or new["input"][draw.prior.STUDY] != sig[draw.prior.STUDY]
        or new["input"]["draw"] != neutral["input"]["draw"]
        or any(grade["input"][k] != sig[k] for k in (draw.plans.STUDY, "height_draw"))
        or any(
            baseline["input"][k] != sig[k]
            for k in (draw.prior.STUDY, "neutral_grade", "height_draw", "regional_draw")
        )
        or any(grade[k] != baseline[k] for k in ("group", "unseen", "novel"))
    ):
        raise ValueError("Control pairing")
    plans = source["plans"]
    owners, groups = draw.groups(plans)
    if new["owners"] != owners or new["entries"].keys() != groups.keys():
        raise ValueError("Stream regrouping")
    past = {**original["plans"], "regional": regional["plans"]["typed"]}
    top = grade["outputs"]
    target = prior.audit.structure(json.loads(ref["geometry_text"]))
    truth = prior.audit.reference(ref)
    scores = {"height": baseline["scores"]["height"]}
    proof = {}
    for owner, draft in new["entries"].items():
        arms = [k for k in draw.ARMS if owners[k] == owner]
        src = draft["previous"]
        if src is not None and past[src]["actions"] != groups[owner]["actions"]:
            raise ValueError("Previously drawn actions changed")
        if (
            draft["drawing"]["status"] == "ok"
            and draft["rules"] != groups[owner]["rules"]
        ):
            raise ValueError("Wrong operations")
        cached = checks.reuse(draft, arms, plans, top, previous, baseline["scores"])
        if cached is None:
            cached = prior.entry_scores(
                draft, arms, plans, top, ref, target, truth, neutral
            )
        answers, proof[owner] = cached
        scores.update(answers)
    for arm in draw.ARMS:
        if arm not in scores:
            failed = dict.fromkeys((*prior.audit.FIELDS, *prior.audit.EXTRA), 0)
            failed["generation_rejected"] = 1
            scores[arm] = {p: dict(failed) for p in prior.POLICIES}
        for r in scores[arm].values():
            r.update(prior.decompose(r, top[arm]))
    actions = {
        k: p.get("actions") for k, p in {**plans, "height": past["height"]}.items()
    }
    change = {}
    for a, b in COMPARISONS:
        different = int(actions[a] != actions[b] or not actions[a])
        if not different and scores[a]["raw"] != scores[b]["raw"]:
            raise ValueError("Common stream drew different geometry")
        change[a + "_" + b] = different
    return {
        **{k: grade[k] for k in ("group", "unseen", "novel")},
        "scores": scores,
        "proof": proof,
        "changed": change,
    }


def split(seq, a, b):
    changed = [r["changed"][a + "_" + b] for r in seq]

    def difference(r, p, m):
        return r["scores"][a][p][m] - r["scores"][b][p][m]

    raw = [difference(r, "raw", "t2") for r in seq]
    final = [difference(r, "predicted", "t2") for r in seq]
    joint = [difference(r, "predicted", "joint") for r in seq]
    out = {
        "n": len(seq),
        "changed": sum(changed),
        "raw": sum(raw),
        "execution": sum(final) - sum(raw),
        "final": sum(final),
    }
    for v, key in enumerate(("same", "different")):
        d = [z for x, z in zip(changed, joint, strict=True) if x == v]
        out[key + "_gained"] = d.count(1)
        out[key + "_lost"] = d.count(-1)
    return out


def gate(t, pairs):
    a = t["all", "incident", "predicted"]
    b = t["all", "height", "predicted"]
    p = next(
        v
        for v in pairs
        if v["group"] == "all"
        and v["arm"] == "incident"
        and v["control"] == "height"
        and v["metric"] == "joint"
    )
    flags = {
        "interval": int(p["lo"] > 0),
        "verified": int(a["verified"] >= b["verified"]),
        "t2": int(a["t2"] >= b["t2"]),
        "cut": int(a["t1_fail"] <= b["t1_fail"]),
        "rejections": int(
            all(
                a[k] <= b[k]
                for k in ("generation_rejected", "relation_rejected", "solver_failed")
            )
        ),
        "fidelity": int(
            all(a[k] + 2000 * a["n"] >= b[k] for k in ("iou_sum", "f1_sum"))
        ),
    }
    return {**flags, "downstream": int(all(flags.values()))}


def tables(rows):
    totals = {}
    pairs = []
    steps = []
    for g, n in control.old.SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Population")
        for arm in ARMS:
            for policy in POLICIES:
                block = [r["scores"][arm][policy] for r in seq]
                sums = {m: sum(z[m] for z in block) for m in block[0]}
                sums.update(
                    iou_sum=sums["iou_ppm"],
                    f1_sum=sums["f1_ppm"],
                    peak_um=max(z["peak_um"] for z in block),
                )
                for m in ("iou_ppm", "f1_ppm", "cd_um"):
                    sums[m] = round(sums[m] / n)
                totals[g, arm, policy] = {
                    "group": g,
                    "arm": arm,
                    "policy": policy,
                    "n": n,
                    **sums,
                }
        for a, b in COMPARISONS:
            steps.append({"group": g, "arm": a, "control": b, **split(seq, a, b)})
        for arm, other in (
            *COMPARISONS,
            *[(a, k) for a in ARMS for k in ("raw", "equal", "mode")],
        ):
            b, policy = (other, "predicted") if other in ARMS else (arm, other)
            metrics = [
                k
                for k in prior.METRICS
                if policy != "raw" or k not in ("joint", "full_rule", "self_pass")
            ]
            diff = [
                [
                    r["scores"][arm]["predicted"][k] - r["scores"][b][policy][k]
                    for k in metrics
                ]
                for r in seq
            ]
            pairs.extend(
                {"group": g, "arm": arm, "control": other, **q}
                for q in checks.paired(seq, metrics, diff)
            )
    return {
        "tuple_drawing_scores.csv": list(totals.values()),
        "tuple_drawing_pairs.csv": pairs,
        "tuple_drawing_steps.csv": steps,
        "tuple_drawing_gate.csv": [gate(totals, pairs)],
    }


def run(root, paired, refs, archive, controls, full, published):
    old.private(root)
    src = read(root / draw.STUDY / "protocol.json")
    base = read(root / prior.STUDY / "protocol.json")
    cfg = read(root / control.STUDY / "protocol.json")
    if (
        src["code"] != digest(Path(draw.__file__))
        or cfg["code"] != digest(Path(control.__file__))
        or base["code"] != digest(Path(prior.__file__))
        or src["spec"] != digest(draw.SPEC)
        or cfg["spec"] != digest(draw.plans.fit.SPEC)
        or any(z["paired"] != digest(paired / "paired.json") for z in (src, base, cfg))
        or base["refs"] != digest(refs)
        or cfg["refs"] != base["refs"]
        or src["archives"][draw.prior.STUDY] != base["archives"][draw.prior.STUDY]
        or src["archives"][draw.plans.STUDY] != cfg["archives"][draw.plans.STUDY]
    ):
        raise ValueError("Input drift")
    parents = {
        draw.STUDY: archive,
        draw.plans.STUDY: src["archives"][draw.plans.STUDY],
        control.STUDY: controls,
        draw.prior.STUDY: src["archives"][draw.prior.STUDY],
        prior.STUDY: BASE,
        "neutral_grade": prior.NEUTRAL,
        "height_draw": draw.plans.CONTROL,
        "regional_draw": draw.prior.ARCHIVES["regional_draw"],
    }
    tag = {
        "code": digest(Path(__file__)),
        "spec": src["spec"],
        "archives": parents,
        "paired": src["paired"],
        "refs": base["refs"],
        "modules": [
            digest(Path(m.__file__))
            for m in (prior, old, control, draw, checks, draw.store)
        ],
        "helpers": signature(
            (
                "grade_neutral_joint",
                "cluster_plan_rules",
                "score_stitch_vertex",
                "score_rule_recovery",
                "score_coupled_images",
                "run_free_boundary",
                "solve_local_seam_graph",
                "guard_cut_geometry",
                "audit_sewn_order",
            )
        ),
    }
    if tag["helpers"] != base["helpers"]:
        raise ValueError("Different checker")
    if full:
        old.base.check(root / STUDY, "first")
    cohort = old.cohort(paired, refs)
    draw.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, cohort[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("archive", "controls"):
        p.add_argument(k)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
