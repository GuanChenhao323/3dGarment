"""Measure reference-assisted interval feasibility for sealed branch predictions."""

import argparse
import json
from pathlib import Path

import audit_ordered_amounts as axis
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_branch_supervision as prev

pred = prev.pred
STUDY = "branch_amount_reach"
SPEC = Path("docs/branch-amount-reach.md")
ARCHIVES = {
    prev.STUDY: "f08c40e94ccbd787aa45cf0661d0f95e7057a40f28ebddeac786fceed0ec156d",
    pred.STUDY: "4f3cfa470636887089a2bf46d1340d3a0f4b53e3ddbba073099aef3c921c2fb4",
    pred.base.STUDY: pred.HEIGHT,
}
CONTROLS = ("height", "permuted")
LEVELS = ("signed", "kind", "direction", "legal", "separate", "shared", "median")


def evaluate(items, sig, ref, m, options):
    scored, gen, base = items
    if (
        any(scored["input"][k] != sig[k] for k in (pred.STUDY, pred.base.STUDY))
        or gen["input"][pred.base.STUDY] != sig[pred.base.STUDY]
    ):
        raise ValueError("Changed image")
    target = axis.rings(
        axis.annotated(
            axis.structure(json.loads(ref["geometry_text"])),
            truth=axis.expected(*axis.reference(ref)),
        ),
        True,
    )
    answers = {}
    height = base["plans"]["height"]
    for mode in prev.MODES:
        results = {}
        for arm in prev.ARMS:
            if arm == "height":
                plan = height
            elif mode == "own":
                plan = gen["plans"][arm]
            else:
                plan = {**height, "operations": gen["fixed"][arm]}
            r = scored["outputs"][mode][arm]
            z = (
                axis.solve(plan, "operations", target, options, m)
                if r["oriented"]
                else [0, 0]
            )
            if z[0] > z[1] or any(
                (z[0] >= j) != bool(r[k])
                for k, j in (
                    ("oriented", 1),
                    ("kind", 2),
                    ("direction", 3),
                    ("full", 7),
                )
            ):
                raise ValueError("Different nominal or median grade")
            results[arm] = [int(v) for v in z]
        answers[mode] = results
    if (
        answers["own"]["height"] != answers["fixed"]["height"]
        or len({v[1] for v in answers["fixed"].values()}) != 1
    ):
        raise ValueError("Changed baseline or fixed layout options")
    return {**{k: scored[k] for k in ("group", "novel", "unseen")}, "levels": answers}


def decision(t, changes):
    a = changes["all", "own", "height"]
    flags = {"reachable": int(a["new"] > 0 and a["new_shared"] * 2 >= a["new"])}
    for mode in prev.MODES:
        flags[mode] = int(
            t["all", mode, "global", "selected"]["shared"]
            >= 5 + max(t["all", mode, m, "selected"]["shared"] for m in CONTROLS)
        )
    return {**flags, "advance": int(all(flags.values()))}


def tables(rows):
    totals = {}
    pairs = []
    changes = {}
    for g, n in axis.SUPPORT.items():
        seq = [v for v in rows if g == "all" or v[g]]
        if n != len(seq):
            raise ValueError("Changed cohort")
        for mode in prev.MODES:
            values = [v["levels"][mode] for v in seq]
            for k in prev.ARMS:
                for j, policy in enumerate(("selected", "any")):
                    totals[g, mode, k, policy] = {
                        "group": g,
                        "mode": mode,
                        "arm": k,
                        "policy": policy,
                        "n": n,
                        **{
                            name: sum(r[k][j] >= level for r in values)
                            for level, name in enumerate(LEVELS, 1)
                        },
                    }
            for k in CONTROLS:
                header = {"group": g, "mode": mode, "control": k, "n": n}
                win = [(r["global"][0], r[k][0]) for r in values]
                delta = [[int(a >= j) - int(b >= j) for j in (3, 6, 7)] for a, b in win]
                for key, d, z in zip(
                    ("direction", "shared", "median"),
                    zip(*delta, strict=True),
                    cluster([v["group"] for v in seq], delta),
                    strict=True,
                ):
                    pairs.append(
                        {
                            **header,
                            "metric": key,
                            "gain": d.count(1),
                            "loss": d.count(-1),
                            "groups": z["groups"],
                            "delta": z["delta_ppm"],
                            "lo": z["lo_ppm"],
                            "hi": z["hi_ppm"],
                        }
                    )
                changes[g, mode, k] = {
                    **header,
                    "new": sum(a >= 3 > b for a, b in win),
                    "new_legal": sum(a >= 4 and b < 3 for a, b in win),
                    "new_shared": sum(a >= 6 and b < 3 for a, b in win),
                    "new_median": sum(a == 7 and b < 3 for a, b in win),
                    "lost": sum(a < 3 <= b for a, b in win),
                    "lost_shared": sum(a < 3 and b >= 6 for a, b in win),
                    "lost_median": sum(a < 3 and b == 7 for a, b in win),
                    "held": sum(min(a, b) >= 3 for a, b in win),
                    "held_gain": sum(a == 7 and 3 <= b < 7 for a, b in win),
                    "held_loss": sum(b == 7 and 3 <= a < 7 for a, b in win),
                }
    return {
        "branch_amount_scores.csv": list(totals.values()),
        "branch_amount_pairs.csv": pairs,
        "branch_amount_transitions.csv": list(changes.values()),
        "branch_amount_gate.csv": [decision(totals, changes)],
    }


def run(root, paired, refs, data, full, published):
    cfg = read(root / prev.STUDY / "protocol.json")
    path = root / "regional_fit/all/done.json"
    if (
        digest(path) != axis.FIT
        or cfg["refs"] != digest(refs)
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["code"] != digest(Path(prev.__file__))
    ):
        raise ValueError("Changed inputs")
    m = read(path)
    options = axis.inventory(m, axis.load_fit(root, data, {"paired": cfg["paired"]}))
    tag = {
        "archives": ARCHIVES,
        "code": digest(Path(__file__)),
        "axis": digest(root / "axis_fit/full.json"),
        "fit": axis.FIT,
        "refs": cfg["refs"],
        "paired": cfg["paired"],
        "spec": digest(SPEC),
        "helpers": signature(
            (
                "audit_ordered_amounts",
                "audit_ordered_bundles",
                "audit_ordered_instructions",
                "fit_bundle_axis",
                "predict_bundle_axis",
                "score_rule_recovery",
                "cluster_plan_rules",
            )
        ),
    }
    if full:
        pred.old.base.check(root / STUDY, "first")
    pop = pred.old.cohort(paired, refs)
    pred.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1], m, options),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
