"""Audit independent spatial drawings before and after each bounded projection."""

import argparse
import json
from pathlib import Path

import grade_neutral_joint as audit
import numpy as np
from audit_sewn_order import levels
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from experiments.structure import draw_height_programs as pred
from sewable.gen.stitch_program import compact, expand

STUDY = "grade_height_programs"
old = pred.old
STRUCTURE = "b2fbdc4f3a93795b56bc64eeedcfd40e244beb21aa37e10abcf151eaa4830a0f"
NEUTRAL = "fbeb24bae490f994e3ec6ab287d34b755c33c029a0e3d5bde28d6d72d31ecc01"
POLICIES = ("raw", *pred.POLICIES)
CONTROLS = (
    ("mean", "predicted"),
    ("reverse", "predicted"),
    ("regional", "predicted"),
    ("height", "mode"),
    ("height", "equal"),
    ("height", "raw"),
)
METRICS = (
    "complete",
    "verified",
    "joint",
    "t2",
    "strict",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
    "full_rule",
    "self_pass",
)


def entry_scores(draft, arms, plans, top, ref, target, truth, control):
    d = draft["drawing"]
    answers = {}
    proof = {}
    if d["status"] != "ok":
        if draft.get("solutions"):
            raise ValueError("Failed drawing has outputs")
        return {}, {"failure": d["status"]}
    obj = d["geometry"]
    status = levels(audit.structure(obj), target)
    for k in arms:
        if (
            any(status[m] != top[k][m] for m in ("incidence", "oriented", "exact"))
            or plans[k]["stitches"] != obj["stitches"]
        ):
            raise ValueError("Contour or partners changed")
    base, tr, p = audit.initial(d, *truth, None)
    trace = audit.as_trace(tr)
    if draft["baseline"] and compact(tr) != compact(control["proof"]["initial"]):
        raise ValueError("Changed historical match")
    ctx = audit.mapping_of(p, ref, trace)
    issues = audit.failures(p)
    commands = audit.expected(*truth)
    exact = status["exact"]
    known = {}
    proof["initial"] = tr
    for k in arms:
        answers[k] = {}
        for method in POLICIES:
            a = "equal" if method in ("equal", "raw") else k + "_" + method
            codes = draft["rules"][a]
            expected = (
                [0] * len(obj["stitches"])
                if a == "equal"
                else plans[k]["mode" if method == "mode" else "operations"]
            )
            if codes != expected:
                raise ValueError("Different issued program")
            sol = (
                {"status": "ok", "step": {"solution": {}, "factor": 0.0}}
                if method == "raw"
                else draft["solutions"][a]
            )
            key = compact(sol)
            label = k + "_" + method
            if key not in known:
                z, q, proof[label] = audit.geometry(
                    p, ctx, trace, base, issues, sol, exact
                )
                known[key] = (z, q, label)
            else:
                z, q, owner = known[key]
                proof[label] = {"reused": owner}
            r = audit.program(
                q, z, expand(obj, codes), commands, obj["stitches"], trace, exact
            )
            if r["peak_um"] > 10000 or method == "raw" and r["peak_um"]:
                raise ValueError("Displacement budget")
            if (
                draft["baseline"]
                and method in ("equal", "raw")
                and r != control["scores"][method]
            ):
                raise ValueError("Changed historical outcome")
            answers[k][method] = r
    return answers, proof


def decompose(r, top):
    oriented = top["oriented"]
    whole = oriented * r["complete"]
    right = whole * r["full_rule"]
    return {
        "oriented": oriented,
        "unmapped": oriented - whole,
        "wrong": whole - right,
        "downstream": right * (1 - r["joint"]),
        "ordered_joint": oriented * r["joint"],
        "off_order": (1 - oriented) * r["joint"],
    }


def evaluate(items, sig, ref):
    new, source, regional, grade, control = items
    if (
        new["input"]["height_draw"] != sig["height_draw"]
        or new["input"]["regional_draw"] != sig["regional_draw"]
        or new["input"]["draw"] != control["input"]["draw"]
        or grade["input"][:2] != [sig["height_draw"], sig["regional_draw"]]
        or int("unseen" in control["tags"]) != grade["unseen"]
    ):
        raise ValueError("Drawing alignment")
    plans = {**source["plans"], "regional": regional["plans"]["typed"]}
    owners, groups = pred.collect(plans)
    if owners != new["owners"] or set(groups) != set(new["entries"]):
        raise ValueError("Different shared drawings")
    target = audit.structure(json.loads(ref["geometry_text"]))
    truth = audit.reference(ref)
    top = grade["outputs"]
    scores = {}
    proof = {}
    for owner, draft in new["entries"].items():
        arms = [k for k in pred.ARMS if owners[k] == owner]
        answers, proof[owner] = entry_scores(
            draft, arms, plans, top, ref, target, truth, control
        )
        scores.update(answers)
    for k in pred.ARMS:
        if k not in scores:
            failed = dict.fromkeys((*audit.FIELDS, *audit.EXTRA), 0)
            failed["generation_rejected"] = 1
            scores[k] = {p: dict(failed) for p in POLICIES}
        for z in scores[k].values():
            z.update(decompose(z, top[k]))
    return {
        "group": grade["group"],
        "unseen": grade["unseen"],
        "novel": grade["novel"],
        "scores": scores,
        "proof": proof,
    }


def decision(t, pairs):
    a = t["all", "height", "predicted"]
    b = t["all", "mean", "predicted"]
    matched = [
        r
        for r in pairs
        if r["group"] == "all" and r["metric"] == "joint" and r["control"] == "mean"
    ]
    (row,) = matched
    flags = {
        "paired": int(row["lo"] > 0),
        "alternatives": int(
            a["joint"] > max(t["all", k, p]["joint"] for k, p in CONTROLS[1:4])
        ),
        "verified": int(
            a["verified"] >= max(b["verified"], t["all", "height", "mode"]["verified"])
        ),
        "cuts": int(a["t1_fail"] <= b["t1_fail"]),
        "fidelity": int(
            all(a[k] >= b[k] - 2000 * a["n"] for k in ("iou_sum", "f1_sum"))
        ),
    }
    return {**flags, "promote": int(all(flags.values()))}


def tables(rows):
    totals = {}
    pairs = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Population")
        for k in pred.ARMS:
            for p in POLICIES:
                v = [r["scores"][k][p] for r in seq]
                sums = {m: sum(z[m] for z in v) for m in v[0]}
                sums.update(
                    iou_sum=sums["iou_ppm"],
                    f1_sum=sums["f1_ppm"],
                    peak_um=max(z["peak_um"] for z in v),
                )
                for m in ("iou_ppm", "f1_ppm", "cd_um"):
                    sums[m] = round(sums[m] / n)
                totals[g, k, p] = {"group": g, "arm": k, "policy": p, "n": n, **sums}
        for k, p in CONTROLS:
            keys = [
                m
                for m in METRICS
                if p != "raw" or m not in ("full_rule", "self_pass", "joint")
            ]
            delta = np.array(
                [
                    [
                        r["scores"]["height"]["predicted"][m] - r["scores"][k][p][m]
                        for m in keys
                    ]
                    for r in seq
                ],
                dtype=float,
            )
            for j, m in enumerate(keys):
                if m.endswith("_ppm"):
                    delta[:, j] /= 1e6
            stats = cluster([r["group"] for r in seq], delta)
            for m, d, q in zip(keys, delta.T, stats, strict=True):
                pairs.append(
                    {
                        "group": g,
                        "control": k if k != "height" else p,
                        "metric": m,
                        "higher": int(sum(d > 0)),
                        "lower": int(sum(d < 0)),
                        "groups": q["groups"],
                        "delta": q["delta_ppm"],
                        "lo": q["lo_ppm"],
                        "hi": q["hi_ppm"],
                    }
                )
    return {
        "height_drawing_scores.csv": list(totals.values()),
        "height_drawing_pairs.csv": pairs,
        "height_drawing_gate.csv": [decision(totals, pairs)],
    }


def run(root, paired, refs, archive, published):
    old.private(root)
    origin = read(root / pred.STUDY / "protocol.json")
    parent = read(root / "height_grade/protocol.json")
    if (
        origin["paired"] != digest(paired / "paired.json")
        or parent["refs"] != digest(refs)
        or origin["code"] != digest(Path(pred.__file__))
        or origin["spec"] != digest(pred.SPEC)
        or origin["archives"] != pred.ARCHIVES
    ):
        raise ValueError("Changed data or code")
    sources = {
        pred.STUDY: archive,
        "height_draw": pred.ARCHIVES["height_draw"],
        "regional_draw": pred.ARCHIVES["regional_draw"],
        "height_grade": STRUCTURE,
        "neutral_grade": NEUTRAL,
    }
    arc = {k: old.bind(root / k, h) for k, h in sources.items()}
    tag = {
        "code": digest(Path(__file__)),
        "archives": sources,
        "spec": origin["spec"],
        "refs": parent["refs"],
        "paired": origin["paired"],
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
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", tag)
    if read(out / "protocol.json") != tag:
        raise ValueError("Different grade")
    h = digest(out / "protocol.json")
    rows = []
    for i, ref in enumerate(old.cohort(paired, refs), 1):
        name = f"case_{i:03d}.json"
        sig = {k: idx[name] for k, idx in arc.items()}
        path = out / name
        if i > 8 and not published and path.exists():
            row = read(path)
            if row.pop("source") != h or row["rank"] != i or row["input"] != sig:
                raise ValueError("Wrong restart")
        else:
            items = [old.checked(root / k, idx, i) for k, idx in arc.items()]
            row = {"rank": i, "input": sig, **evaluate(items, sig, ref)}
            if not published and not path.exists():
                tmp = path.with_suffix(".pending")
                try:
                    record_json(tmp, json.loads(compact({"source": h, **row})))
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
        rows.append(row)
        if i == 8:
            pred.model.save(out, "first", rows, published)
        if i % 25 == 0:
            print(i, flush=True)
    pred.model.save(out, "all", rows, published, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
