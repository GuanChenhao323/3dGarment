"""Score frozen-geometry lookup controls against the same reference declarations."""

import argparse
import json
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from score_stitch_program import reference

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model
from experiments.structure import gather_opportunity as audit
from experiments.structure import grade_blind_radius as base
from experiments.structure import neutral_lookup as src

SPEC = src.SPEC
STUDY = "grade_neutral_lookup"
PARENTS = {
    audit.STUDY: "e875419ce7f4d97abf615b60160b2ca04a68590fb8542d3a67ed4b4a05ccb713",
    base.STUDY: audit.ARCHIVES[base.STUDY],
    "draw": src.ARCHIVES["draw"],
}
CONTROLS = ("local", "fixed")
METRICS = ("signed_verified", "signed_joint")


def evaluate(items, sig, ref, pilot):
    pred, elig, prior, raw = items
    if (
        pred["input"][1:] != prior["input"][1:4]
        or elig["input"][1:3] != sig[2:]
        or pred["input"][0] != raw["input"]
        or pred["input"][1] != sig[3]
    ):
        raise ValueError("Wrong reference stream")
    d = raw["drawings"][raw["owners"]["joint"]]["free"]["drawing"]
    target = old.structure(json.loads(ref["geometry_text"]))
    gt = reference(ref)
    top = old.compare(old.structure(d["geometry"]), target)
    scores = {}
    proof = {}
    cache = {}
    for k in src.ARMS:
        u = pred["owners"][k]
        sol = pred["solutions"][u]
        decl = pred["decl"][k]
        key = (u, model.compact(decl))
        if k in ("late", "equal10"):
            s = prior["scores"][k]
            if s["signed_verified"] != elig["late" if k == "late" else "equal"]:
                raise ValueError("Control changed")
        if k in CONTROLS and key in cache:
            s = scores[cache[key]]
            proof[k] = {"owner": cache[key]}
        elif k in CONTROLS or pilot:
            entry = {"drawing": d, "solution": sol, "rules": pred["rules"][k]}
            test, record = base.prior.assess(entry, decl, top, ref, target, gt)
            if k in CONTROLS:
                s = test
                proof[k] = record
            elif test != s:
                raise ValueError("Pilot drift")
        if s["complete"] != elig["complete"]:
            raise ValueError("Correspondence drift")
        scores[k] = s
        cache.setdefault(key, k)
    return {
        **{
            k: elig[k]
            for k in ("contour", "unseen", "novel", "required", "gain", "loss")
        },
        "scores": scores,
        "proof": proof,
    }


def overlap(rows, k):
    def verified(r, a):
        return r["scores"][a]["signed_verified"]

    common = sum(r["gain"] * verified(r, k) for r in rows)
    return {
        "arm": k,
        "shared": common,
        "late_only": sum(r["gain"] for r in rows) - common,
        "control_only": sum(
            int(
                verified(r, k)
                and not verified(r, "equal10")
                and not verified(r, "late")
            )
            for r in rows
        ),
        "late_wins_outside": sum(
            int(not r["gain"] and verified(r, "late") and not verified(r, k))
            for r in rows
        ),
        "control_wins_outside": sum(
            int(not r["gain"] and verified(r, k) and not verified(r, "late"))
            for r in rows
        ),
    }


def tables(rows):
    totals = []
    paired = []
    groups = []
    decision = []
    for name, n in (("all", 500), ("required", 338), ("unseen", 111), ("novel", 42)):
        sub = [r["scores"] for r in rows if name == "all" or r[name]]
        if len(sub) != n:
            raise ValueError("Changed denominator")
        sums = {}
        for k in src.ARMS:
            s = {f: sum(r[k][f] for r in sub) for f in base.prior.FIELDS}
            sums[k] = s
            totals.append(
                {
                    "group": name,
                    "n": n,
                    "arm": k,
                    **s,
                    **{f: round(s[f] / n) for f in base.MEANS},
                }
            )
        for k in CONTROLS:
            paired.extend(base.contrast(sub, "late", k, {"group": name, "n": n}))
            if name != "all":
                continue
            delta = np.array([[r["late"][f] - r[k][f] for f in METRICS] for r in sub])
            stats = cluster([r["contour"] for r in rows], delta)
            for f, z in zip(METRICS, stats, strict=True):
                if z["groups"] != 325:
                    raise ValueError("Wrong groups")
                groups.append({"arm": k, "metric": f, **z})
            checks = base.prior.gate(sums[k], sums["late"], n)
            decision.append(
                {
                    "arm": k,
                    "counts": checks,
                    "lower_ppm": stats[0]["lo_ppm"],
                    "pass": int(checks and stats[0]["lo_ppm"] > 0),
                }
            )
    if sum(r["gain"] for r in rows) != 22 or sum(r["loss"] for r in rows) != 1:
        raise ValueError("Different equality contrast")
    return {
        "neutral_lookup_scores.csv": totals,
        "neutral_lookup_pairs.csv": paired,
        "neutral_lookup_clusters.csv": groups,
        "neutral_lookup_gate.csv": decision,
        "neutral_lookup_overlap.csv": [overlap(rows, k) for k in CONTROLS],
    }


def run(root, paired, refs, published):
    old.private(root)
    path = root / src.STUDY
    tag = old.read(path / "protocol.json")
    orig = old.read(root / audit.STUDY / "protocol.json")
    if (
        tag["code"] != old.digest(Path(src.__file__))
        or tag["spec"] != old.digest(SPEC)
        or tag["archives"] != src.ARCHIVES
        or tag["paired"] != old.digest(paired / "paired.json")
        or orig["paired"] != tag["paired"]
        or orig["refs"] != old.digest(refs)
    ):
        raise ValueError("Inputs drift")
    archives = {src.STUDY: old.digest(path / "all/done.json"), **PARENTS}
    arc = [(root / k, old.bind(root / k, h)) for k, h in archives.items()]
    if sorted(arc[0][1]) != [f"case_{i:03d}.json" for i in range(1, 501)]:
        raise ValueError("Incomplete drawings")
    cohort = old.cohort(paired, refs)
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": archives,
        "paired": tag["paired"],
        "refs": orig["refs"],
        "draw": tag["code"],
        "grade": old.digest(Path(base.prior.__file__)),
        "base": old.digest(Path(model.__file__)),
        "matcher": old.digest(Path(model.match.__file__)),
        "contrast": old.digest(Path(base.__file__)),
        "helpers": model.signature(
            (
                "cluster_plan_rules",
                "score_stitch_program",
                "score_rule_recovery",
                "audit_joint_ease",
                "grade_redraw",
                "summarize_visual_mates",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Changed protocol")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            z = evaluate(items, sig, cohort[i - 1], i <= 8)
            rows.append({"rank": i, "input": sig, **z})
            if i % 25 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "paired", "refs"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
