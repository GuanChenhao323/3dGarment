"""Attribute end-to-end changes to layout, retrieval and image-specific commands."""

import argparse
import json
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import draw_supervision as draw
from experiments.structure import grade_height_controls as control
from experiments.structure import grade_height_programs as prior
from sewable.gen.stitch_program import compact

old = draw.old
STUDY = "grade_supervision"
ARMS = ("height", *draw.ARMS)
POLICIES = {
    k: prior.POLICIES if k in ("height", "shuffled") else ("raw", "equal", "mode")
    for k in ARMS
}


def reuse(draft, arms, plans, top, previous, scores):
    owner = draft["previous"]
    if owner is None or draft["drawing"]["status"] != "ok":
        return None
    orig = previous["entries"][owner]
    if compact(draft["drawing"]) != compact(orig["drawing"]):
        raise ValueError("Cached coordinates changed")
    known = {}
    for k in draw.prior.ARMS:
        if previous["owners"][k] != owner:
            continue
        for policy in ("equal", "mode", "predicted"):
            key = policy if policy == "equal" else k + "_" + policy
            known[compact([orig["rules"][key], orig["solutions"][key]])] = (k, policy)
    answers = {}
    detail = {}
    for arm in arms:
        if (
            draft["drawing"]["geometry"]["stitches"] != plans[arm]["stitches"]
            or top[arm]["oriented"] != scores[owner]["raw"]["oriented"]
        ):
            raise ValueError("Cached stitches changed")
        answers[arm] = {"raw": scores[owner]["raw"].copy()}
        for method in ("equal", "mode", "predicted"):
            k = method if method == "equal" else arm + "_" + method
            key = compact([draft["rules"][k], draft["solutions"][k]])
            if key not in known:
                return None
            src, policy = known[key]
            answers[arm][method] = scores[src][policy].copy()
            detail[arm + "_" + method] = [src, policy]
    return answers, {"same_drawing": owner, "reused": detail}


def evaluate(items, sig, ref):
    new, source, grade, previous, baseline, neutral, original, regional = items
    if (
        new["input"][draw.plans.STUDY] != sig[draw.plans.STUDY]
        or new["input"][draw.prior.STUDY] != sig[draw.prior.STUDY]
        or new["input"]["draw"] != neutral["input"]["draw"]
        or grade["input"][:2] != [sig[draw.plans.STUDY], sig["height_draw"]]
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
        cached = reuse(draft, arms, plans, top, previous, baseline["scores"])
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
        if arm != "shuffled" and scores[arm].pop("predicted") != scores[arm]["mode"]:
            raise ValueError("Structural policy commands changed")
    return {
        **{k: grade[k] for k in ("group", "unseen", "novel")},
        "scores": scores,
        "proof": proof,
    }


def differences(scores):
    a = scores["direct"]["raw"]["t2"]
    h = scores["height"]
    b, c, d = [h[k]["t2"] for k in ("raw", "mode", "predicted")]
    return {"layout": b - a, "lookup": c - b, "reader": d - c, "total": d - a}


def decision(t, pairs):
    p = {
        (r["arm"], r["policy"]): r
        for r in pairs
        if r["group"] == "all" and r["metric"] == "joint"
    }
    a = t["all", "height", "predicted"]
    ref = t["all", "direct", "raw"]
    flags = {
        "direct": int(p["direct", "mode"]["lo"] > 0),
        "marginal": int(p["marginal", "mode"]["lo"] > 0),
        "height_mode": int(a["joint"] > t["all", "height", "mode"]["joint"]),
        "shuffled": int(a["joint"] > t["all", "shuffled", "predicted"]["joint"]),
        "verified": int(a["verified"] >= t["all", "direct", "mode"]["verified"]),
        "cut": int(a["t1_fail"] <= ref["t1_fail"]),
        "fidelity": int(
            all(a[m] >= ref[m] - 2000 * a["n"] for m in ("iou_sum", "f1_sum"))
        ),
    }
    return {**flags, "benefit": int(all(flags.values()))}


def paired(seq, keys, values):
    d = np.asarray(values, dtype=float)
    for j, m in enumerate(keys):
        if m.endswith("_ppm"):
            d[:, j] /= 1e6
    stats = cluster([r["group"] for r in seq], d)
    return [
        {
            "metric": m,
            "higher": int(sum(col > 0)),
            "lower": int(sum(col < 0)),
            "groups": z["groups"],
            "delta": z["delta_ppm"],
            "lo": z["lo_ppm"],
            "hi": z["hi_ppm"],
        }
        for m, col, z in zip(keys, d.T, stats, strict=True)
    ]


def tables(rows):
    totals = {}
    pairs = []
    steps = []
    for g, n in control.baseline.SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Population")
        for arm in ARMS:
            for policy in POLICIES[arm]:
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
                if (arm, policy) == ("height", "predicted"):
                    continue
                metrics = [
                    m
                    for m in prior.METRICS
                    if policy != "raw" or m not in ("full_rule", "self_pass", "joint")
                ]
                delta = [
                    [r["scores"]["height"]["predicted"][m] - b[m] for m in metrics]
                    for r, b in zip(seq, block, strict=True)
                ]
                pairs.extend(
                    {"group": g, "arm": arm, "policy": policy, **v}
                    for v in paired(seq, metrics, delta)
                )
        deltas = [differences(r["scores"]) for r in seq]
        steps.extend(
            {"group": g, **z}
            for z in paired(seq, list(deltas[0]), [list(d.values()) for d in deltas])
        )
    return {
        "supervision_drawing_scores.csv": list(totals.values()),
        "supervision_drawing_pairs.csv": pairs,
        "supervision_drawing_t2.csv": steps,
        "supervision_drawing_gate.csv": [decision(totals, pairs)],
    }


def run(root, paired, refs, archive, controls, height, published):
    old.private(root)
    src = read(root / draw.STUDY / "protocol.json")
    base = read(root / prior.STUDY / "protocol.json")
    cfg = read(root / control.STUDY / "protocol.json")
    if (
        src["code"] != digest(Path(draw.__file__))
        or cfg["code"] != digest(Path(control.__file__))
        or base["code"] != digest(Path(prior.__file__))
        or src["spec"] != digest(draw.SPEC)
        or src["spec"] != cfg["spec"]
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
        prior.STUDY: height,
        "neutral_grade": prior.NEUTRAL,
        "height_draw": draw.plans.HEIGHT,
        "regional_draw": draw.prior.ARCHIVES["regional_draw"],
    }
    tag = {
        "code": digest(Path(__file__)),
        "spec": src["spec"],
        "archives": parents,
        "paired": src["paired"],
        "refs": base["refs"],
        "modules": [digest(Path(m.__file__)) for m in (prior, old, control, draw)],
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
    cohort = old.cohort(paired, refs)
    draw.stage(
        root,
        STUDY,
        tag,
        True,
        published,
        lambda i, items, sig: evaluate(items, sig, cohort[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("archive", "controls", "height"):
        p.add_argument(k)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
