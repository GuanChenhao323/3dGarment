"""Grade only sealed autonomous count challenges, including every failed proposal."""

import argparse
import json
from pathlib import Path

import audit_ordered_amounts as axis
import numpy as np
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_image_center as grader
from experiments.structure import predict_contact_votes as pred

grade, levels, parent, store, ordered, reach = (
    grader.grade,
    grader.levels,
    grader.parent,
    grader.store,
    grader.ordered,
    grader.reach,
)
prior = pred.original.STUDY
STUDY = "grade_contact_votes"
SPEC = pred.SPEC
FIELDS, GROUPS = grader.FIELDS, grader.GROUPS
ARMS = ("joint", *pred.ARMS)
require = pred.require


def totals(data):
    sizes, seams = data
    edges = {tuple(sorted((a[0], b[0]))) for a, b, _ in seams if a[0] != b[0]}
    return [len(sizes), len(seams), len(edges)]


def evaluate(items, sig, ref, reg, options, m, support):
    row, original, *other = items
    require(set(row["plans"]) == set(row["votes"]) == set(pred.ARMS))
    # Adapt arm names only at the boundary of the frozen S390 scorer.
    labels = dict(zip(ARMS, grader.ARMS, strict=True))
    renamed = {**row, "plans": {labels[k]: v for k, v in row["plans"].items()}}
    out = grader.evaluate([renamed, original, *other], sig, ref, reg, options, m)
    out["results"] = {k: out["results"][alias] for k, alias in labels.items()}
    target = totals(grade.old.structure(json.loads(ref["geometry_text"])))
    old = original["plans"]["joint"]
    require(row["old"] == totals(levels.named(old)))
    near = np.array(row["neighbors"])
    require(near.shape == (16, 3) and all(tuple(a) in support for a in near))
    for d, k in enumerate(ARMS, 1):
        result = out["results"][k]
        if k == "joint":
            final = row["old"]
        else:
            info = row["votes"][k]
            final = totals(levels.named(row["plans"][k]))
            mode, high, low = pred.vote(near, row["old"], d)
            status = info["status"]
            require((mode, high, low) == (info["mode"], info["high"], info["low"]))
            require(final == info["final"] and (status == "keep") == (high == low))
            result.update(
                {
                    t: int(status == t)
                    for t in ("accept", "decline", "keep", "infeasible", "node_limit")
                }
            )
            require(
                sum(
                    result[t]
                    for t in ("accept", "decline", "keep", "infeasible", "node_limit")
                )
                == 1
            )
            if status in ("accept", "decline"):
                alt = info["alternate"]
                require(totals(levels.named(alt))[:d] == mode)
                require(abs(alt["regret"] - old["regret"] - info["cost"]) < 1e-4)
                require((status == "accept") == pred.choose(high, low, info["cost"]))
            require(
                row["plans"][k] == (info["alternate"] if status == "accept" else old)
            )
            result["mode_hit"] = int(mode == target[:d])
            result["mode_two"] = int(mode[:2] == target[:2])
        result["right_two"] = int(final[:2] == target[:2])
        result["right_three"] = int(final == target)
        result["seen_three"] = int(tuple(target) in support)
    a, b = (out["results"][k] for k in pred.ARMS)
    for field in (
        "mode_two",
        "right_two",
        "right_three",
        "incidence",
        "oriented",
        "full",
    ):
        b["gain_" + field] = int(b[field] > a[field])
        b["loss_" + field] = int(b[field] < a[field])
    return out


def tables(rows):
    t = {}
    pairs = []
    for g, n in GROUPS.items():
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Population drift")
        for k in ARMS:
            t[g, k] = {
                "group": g,
                "arm": k,
                "n": n,
                **{
                    m: sum(r["results"][k][m] for r in sub)
                    for m in sub[0]["results"][k]
                },
            }
        for k in ("joint", "pair"):
            diff = [
                [r["results"]["triple"][m] - r["results"][k][m] for m in FIELDS]
                for r in sub
            ]
            pairs.extend(
                {"group": g, "control": k, **s}
                for s in parent.old.intervals(sub, FIELDS, diff)
            )

    def criteria(arm):
        return {
            "novel": int(
                t["novel", arm]["incidence"] >= t["novel", "joint"]["incidence"] + 3
            ),
            "signed": int(
                t["novel", arm]["oriented"] > t["novel", "joint"]["oriented"]
            ),
            "external": int(
                t["external_new", arm]["incidence"]
                >= t["external_new", "joint"]["incidence"]
            ),
            "retain": int(
                all(
                    t["all", arm][m] >= t["all", "joint"][m] - 5
                    for m in ("oriented", "full")
                )
            ),
            "valid": int(not t["all", arm]["failed"]),
        }

    gate = criteria("triple")
    gate["over_pair"] = int(
        t["novel", "triple"]["incidence"] > t["novel", "pair"]["incidence"]
    )
    metrics = tuple(rows[0]["results"]["joint"])
    scores = [{k: r[k] for k in ("group", "arm", "n", *metrics)} for r in t.values()]
    choices = [
        {
            k: v
            for k, v in r.items()
            if k not in metrics or k in ("right_two", "right_three", "seen_three")
        }
        for r in t.values()
        if r["arm"] != "joint"
    ]
    change = [
        {
            k: v
            for k, v in r.items()
            if k in ("group", "n") or k.startswith(("gain_", "loss_"))
        }
        for r in choices
        if r["arm"] == "triple"
    ]
    return {
        "contact_votes_scores.csv": scores,
        "contact_votes_changes.csv": change,
        "contact_votes_choices.csv": [
            {k: v for k, v in r.items() if not k.startswith(("gain_", "loss_"))}
            for r in choices
        ],
        "contact_votes_pairs.csv": pairs,
        "contact_votes_gate.csv": [{**gate, "draw": int(all(gate.values()))}],
    }


def run(root, paired, refs, data, archive, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    old = read(root / parent.old.STUDY / "protocol.json")
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or old["paired"] != cfg["paired"]
        or old["refs"] != digest(refs)
        or cfg["code"] != digest(Path(pred.__file__))
        or cfg["spec"] != digest(pred.SPEC)
        or cfg["archives"] != {prior: pred.CONTROL}
        or old["code"] != digest(Path(parent.old.__file__))
    ):
        raise ValueError("Inconsistent evaluation")
    m = read(root / "regional_fit/all/done.json")
    options = axis.inventory(m, axis.load_fit(root, data, {"paired": cfg["paired"]}))
    reg = levels.Registry()
    tag = {
        "axis": digest(root / "axis_fit/full.json"),
        "fit": axis.FIT,
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "ordered": digest(SPEC),
        "paired": cfg["paired"],
        "refs": old["refs"],
        "archives": {
            pred.STUDY: archive,
            prior: pred.CONTROL,
            parent.old.STUDY: parent.SOURCE,
            levels.STUDY: "ece63acef2507660a80b7493d72544a7ca1311b0a18a97ecd79efac685fd9bad",
        },
        "modules": [
            digest(Path(m.__file__))
            for m in (pred, grade, store, ordered, parent.old, levels, reach, grader)
        ],
        "helpers": signature(
            (
                "grade_typed_links",
                "audit_ordered_amounts",
                "audit_ordered_bundles",
                "fit_bundle_axis",
                "predict_bundle_axis",
                "score_rule_recovery",
                "score_stitch_program",
                "audit_ordered_instructions",
                "grade_conditional_links",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    support = set(map(tuple, cfg["support"]))
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(
            items, sig, pop[i - 1], reg, options, m, support
        ),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
