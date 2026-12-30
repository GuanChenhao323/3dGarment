"""Audit the changed numbers and the applicability of a gather-only reader."""

import argparse
import json
from collections import Counter
from pathlib import Path

from compare_visible_repairs import pair
from paired8_transfer import load_sources
from predict_stitch_program import digest
from score_stitch_program import reference
from seam_fragments import signature

from experiments.structure import grade_neighbor_gather_readout as audit

check = audit.check
store = audit.store
STUDY = "readout_applicability"
ARCHIVES = {
    audit.pred.STUDY: "bb3a4729bd50056bee2d000f533b17b82bb0c1336652306b1aa35830831882b1",
    audit.STUDY: "717cd5ffe743089fd2473e89407cd79b19cd8171ca835620b45250a5d3b59261",
}
OPTIONS = ("context", "reverse")
CATEGORIES = ("unmatched", "type", "donor", "both_pass", "both_fail", "gain", "loss")


def classify(op, alternative, stitch, link, truth):
    check(op[:3] == alternative[:3] and op[0] == "gather")
    if link["gt"] is None:
        return "unmatched"
    gt, decl = truth
    a, b = map(tuple, link["gt"])
    c = decl.seam_relation_for_stitch(a, b)
    check(c.type == link["type"])
    if c.type != "gather":
        return "type"
    side = int(tuple(op[1]) != tuple(stitch[0]))
    if (a, b)[side] != tuple(c.args["a"]):
        return "donor"
    length = gt.edge(tuple(c.args["b"])).length()
    r = c.args["r"]
    passed = [abs(x[3] - r) * length <= 3 * r for x in (op, alternative)]
    return ("both_fail", "gain", "loss", "both_pass")[
        2 * int(passed[0]) + int(passed[1])
    ]


def study(plan, grades, stitches, links, truth):
    index = {pair(*s[:2]): i for i, s in enumerate(stitches)}
    check(len(stitches) == len(index) == len(links))
    baseline = grades["contour"]
    initial = plan["ops"]["contour"]
    missing = {j for j in range(len(links)) if j not in baseline["hit"]}
    eligible = bool(
        missing
        and baseline["complete"]
        and baseline["side"] == len(links)
        and all(links[j]["type"] == "gather" for j in missing)
    )
    result = {}
    for mode in OPTIONS:
        changed = {}
        for u, v in zip(initial, plan["ops"][mode], strict=True):
            if u == v:
                continue
            j = index[pair(*u[1:3])]
            cat = classify(u, v, stitches[j], links[j], truth)
            check(j not in changed and links[j]["stitch"] == j)
            check((j in baseline["hit"]) == (cat in ("both_pass", "loss")))
            check((j in grades[mode]["hit"]) == (cat in ("both_pass", "gain")))
            changed[j] = cat
        check(len(changed) == grades[mode]["address_changes"])
        result[mode] = {
            "categories": {str(k): v for k, v in changed.items()},
            "eligible": int(eligible),
            "any_wrong": int(eligible and not missing.isdisjoint(changed)),
            "all_wrong": int(eligible and missing <= changed.keys()),
            "complete": int(bool(changed) and baseline["complete"]),
        }
    return result


def case(i, items, sig, src):
    plan, grades = items
    get, _, _, texts, refs = src
    _, g, h = get(i)
    check(
        grades["input"][audit.pred.STUDY] == sig[audit.pred.STUDY]
        and plan["source_row"] == h["draw8"]
    )
    truth = reference(refs[i - 1])
    outputs = {}
    for key in audit.SOURCES:
        y = plan["policies"][key]
        if y is None:
            continue
        arm = key.split("_")[0]
        stitches = json.loads(texts[arm][i - 1])["stitches"]
        outputs[key] = study(
            y, grades["results"][key], stitches, g["proof"][arm]["initial"], truth
        )
    return {"results": outputs}


def tables(rows):
    totals = []
    for key in audit.SOURCES:
        for mode in OPTIONS:
            sub = [r["results"][key][mode] for r in rows if key in r["results"]]
            pool = Counter(c for x in sub for c in x["categories"].values())
            totals.append(
                {
                    "policy": key,
                    "method": mode,
                    "n": len(rows),
                    "valid": len(sub),
                    "changed": sum(bool(x["categories"]) for x in sub),
                    "changes": sum(pool.values()),
                    **{
                        k: sum(x[k] for x in sub)
                        for k in ("complete", "eligible", "any_wrong", "all_wrong")
                    },
                    **{k: pool[k] for k in CATEGORIES},
                }
            )
    return {"neighbor_applicability.csv": totals}


def run(root, val, adr, refs, full, published):
    store.old.private(root)
    hashes, *src = load_sources(val, adr, refs)
    tag = {
        "archives": ARCHIVES,
        "code": digest(Path(__file__)),
        "refs": digest(refs),
        "sources": hashes,
        "modules": [digest(Path(m.__file__)) for m in (store, audit, audit.pred)],
        "helpers": signature(
            (
                "paired8_transfer",
                "compare_visible_repairs",
                "score_stitch_program",
                "predict_stitch_program",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: case(i, items, sig, src),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
