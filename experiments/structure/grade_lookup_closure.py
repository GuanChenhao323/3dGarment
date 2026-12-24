"""Compare simple gather policies on the original independent grading pipeline."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.structure import grade_projected_closure as grade
from experiments.structure import pair_magnitude as demand
from experiments.structure import project_lookup_closure as src
from sewable.gen.stitch_program import compact

old = src.old
model = src.model
screen = src.screen
STUDY = "grade_lookup_closure"
OLD = {
    grade.STUDY: "af528f4c4ea873f3feb195fbceff74eccd1bf075cae3059afe22706be2e6b0a4",
    "audit_vector_correspondence": grade.ARCHIVES["audit_vector_correspondence"],
    "gather_separation": demand.ARCHIVES["gather_separation"],
}
ARMS = src.lookup.ARMS
METRICS = (
    "complete",
    "signed_verified",
    "signed_joint",
    "full_rule",
    "self_pass",
    "t1_fail",
    "t2",
    "iou_ppm",
    "f1_ppm",
)


def score(entries, orig, assess, pilot):
    cache = {}
    scores = {}
    proof = {}
    for k in ARMS:
        e = entries[k]
        key = compact(e)
        if k in ("predicted", "equal"):
            z = grade.subset(orig[k])
            proof[k] = {"archive": k}
            if pilot and grade.subset(assess(e)[0]) != z:
                raise ValueError("Control replay drift")
        elif key in cache:
            z = scores[cache[key]]
            proof[k] = {"owner": cache[key]}
        else:
            s, proof[k] = assess(e)
            z = grade.subset(s)
        if key in cache and scores[cache[key]] != z:
            raise ValueError("Inconsistent scores")
        if z["signed_joint"] != z["signed_verified"] * z["full_rule"] * z["self_pass"]:
            raise ValueError("Joint drift")
        scores[k] = z
        cache.setdefault(key, k)
    return scores, proof


def evaluate(items, sig, ref, pilot):
    projection, original, v, sep = items[6:]
    if (
        projection["input"] != sig[:6]
        or original["input"][:4] != sig[:4]
        or original["input"][9] != sig[8]
        or sep["input"][:3] != [original["input"][4], sig[1], sig[2]]
        or sep["order_key"] != compact(original["key"])
        or original["eligible"] != sep["order"]
        or v["levels"]["oriented"] != original["eligible"]
        or any(original[k] != v[k] for k in ("unseen", "novel"))
    ):
        raise ValueError("Unpaired inputs")
    entries, _ = src.project(items[:6], sig[:6], receipt=projection)
    gt = grade.prior.reference(ref)
    target = old.structure(json.loads(ref["geometry_text"]))

    def assess(e):
        return grade.prior.assess(e, e["rules"], v["levels"], ref, target, gt)

    scores, proof = score(entries, original["scores"], assess, pilot)
    return {
        **{k: original[k] for k in ("key", "eligible", "unseen", "novel")},
        "separated": int(sep["group"] == "separated"),
        "scores": scores,
        "proof": proof,
    }


def effects(seq, group):
    pairs = [(k, f) for k in ARMS[1:] for f in METRICS]
    xs = np.array(
        [
            [
                (r["scores"]["predicted"][f] - r["scores"][k][f])
                / (1000000 if f.endswith("_ppm") else 1)
                for k, f in pairs
            ]
            for r in seq
        ],
        dtype=float,
    )
    bounds = screen.prior.interval(xs)
    orders = screen.prior.cluster([r["key"] for r in seq], xs.tolist())
    for (k, f), (mean, lo, hi), o, vs in zip(pairs, bounds, orders, xs.T, strict=True):
        if mean != o["delta_ppm"]:
            raise ValueError("Mismatched estimates")
        yield {
            "group": group,
            "metric": f,
            "control": k,
            "gain": int(sum(vs > 0)),
            "loss": int(sum(vs < 0)),
            "delta_ppm": int(mean),
            "lo": int(lo),
            "hi": int(hi),
            "orders": o["groups"],
            "cluster_lo": o["lo_ppm"],
            "cluster_hi": o["hi_ppm"],
        }


def decision(a, b, n, lower):
    gates = {f: int(a[f] > b[f]) for f in ("signed_verified", "signed_joint")}
    gates.update(
        order=int(lower > 0),
        cut=int(a["t1_fail"] <= b["t1_fail"]),
        t2=int(a["t2"] >= b["t2"]),
    )
    gates.update({f: int(a[f] >= b[f] - 1000 * n) for f in ("iou_ppm", "f1_ppm")})
    return {**gates, "pass": int(all(gates.values()))}


def discordance(scores, k):
    wins = [s[k]["t2"] for s in scores if s["predicted"]["t2"] > s["equal"]["t2"]]
    losses = [s[k]["t2"] for s in scores if s["predicted"]["t2"] < s["equal"]["t2"]]
    return {
        "arm": k,
        "wins": len(wins),
        "preserved": sum(wins),
        "losses": len(losses),
        "recovered": sum(losses),
    }


def tables(rows):
    totals = []
    pairs = []
    gates = []
    sep = [r for r in rows if r["separated"]]
    if len(sep) != 296 or sum(r["eligible"] for r in sep) != 143:
        raise ValueError("Wrong demand group")
    for group, seq in (*screen.groups(rows), ("separated", sep)):
        n = len(seq)
        sums = {}
        for k in ARMS:
            sums[k] = {f: sum(r["scores"][k][f] for r in seq) for f in grade.FIELDS}
            totals.append(
                {
                    "group": group,
                    "arm": k,
                    "n": n,
                    **{
                        f: round(x / n) if f.endswith("_ppm") else x
                        for f, x in sums[k].items()
                    },
                }
            )
        pairs.extend(effects(seq, group))
        if group == "all":
            for z in pairs:
                if (
                    z["metric"] == "signed_joint"
                    and z["control"] in src.lookup.CONTROLS
                ):
                    k = z["control"]
                    gates.append(
                        {
                            "control": k,
                            **decision(sums["predicted"], sums[k], n, z["cluster_lo"]),
                        }
                    )
    discord = [discordance([r["scores"] for r in rows], k) for k in ARMS]
    if any((d["wins"], d["losses"]) != (33, 81) for d in discord) or len(gates) != 2:
        raise ValueError("Wrong contrasts")
    return {
        "lookup_closure_scores.csv": totals,
        "lookup_closure_pairs.csv": pairs,
        "lookup_closure_discordance.csv": discord,
        "lookup_closure_gate.csv": gates,
    }


def run(root, paired, refs, projection, published):
    old.private(root)
    out = root / STUDY
    before = old.read(root / grade.STUDY / "protocol.json")
    blind = old.read(root / src.STUDY / "protocol.json")
    if (
        before["paired"] != old.digest(paired / "paired.json")
        or before["refs"] != old.digest(refs)
        or before["code"] != old.digest(Path(grade.__file__))
        or blind["code"] != old.digest(Path(src.__file__))
        or blind["archives"] != src.ARCHIVES
        or blind["spec"] != old.digest(src.SPEC)
    ):
        raise ValueError("Parent drift")
    archives = {**src.ARCHIVES, src.STUDY: projection, **OLD}
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": blind["spec"],
        "archives": archives,
        "paired": before["paired"],
        "refs": before["refs"],
        "modules": [
            old.digest(Path(m.__file__))
            for m in (src, grade, screen, grade.prior, model, model.match)
        ],
        "helpers": model.signature(
            (
                "grade_redraw",
                "audit_joint_ease",
                "score_rule_recovery",
                "summarize_visual_mates",
                "cluster_plan_rules",
            )
        ),
    }
    if stamp["helpers"] != before["helpers"]:
        raise ValueError("Grader drift")
    source = src.protocol(out, stamp, published)
    cohort = old.cohort(paired, refs)
    rows = []
    for i, sig, items in src.stream(root, archives):
        stored = src.resume(out, source, i, sig, published)
        if published or not stored or i <= 8:
            row = {
                "rank": i,
                "input": sig,
                **evaluate(items, sig, cohort[i - 1], i <= 8),
            }
        else:
            row = {k: v for k, v in stored.items() if k != "source"}
        rows.append(row)
        src.checkpoint(out, source, rows, published)
    model.save(out, "all", rows, published, tables(rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    cli.add_argument("projection")
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
