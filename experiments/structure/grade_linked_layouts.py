"""Score availability of signed commands among four independently proposed layouts."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_ordered_instructions import annotated, rings
from audit_realized_graphs import named
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_inventory as check
from experiments.structure import linked_layouts as pred

STUDY = "grade_linked_layouts"
parent = check.parent
grade = check.grade
store = pred.store
ordered = check.ordered
FIELDS = ("incidence", "oriented", "exact", "full", "exact_full", "named")
ARMS = ("joint", *pred.ARMS)
GROUPS = check.GROUPS


def graph_key(plan):
    sizes, links = named(plan)
    edges = Counter(tuple(sorted([p, q])) for (p, _), (q, _), _ in links)
    return tuple(sorted(sizes)), tuple(sorted(edges.items()))


def evaluate(items, sig, ref):
    row, control, history = items
    k = pred.prior.STUDY
    if any(item["input"][k] != sig[k] for item in (row, history)) or set(
        row["lists"]
    ) != set(pred.ARMS):
        raise ValueError("Different predictions")
    target = grade.old.structure(json.loads(ref["geometry_text"]))
    truth = grade.expected(*grade.reference(ref))
    desired = ordered.counts(v[0] for v in truth.values())
    gt = annotated(target, truth=truth)
    baseline = {k: rings(gt, k == "sewn") for k in ("exact", "sewn")}

    def one(v):
        if "actions" not in v:
            if "failure" not in v:
                raise ValueError("No rejection")
            return {**dict.fromkeys(FIELDS, 0), "failed": 1}
        z = grade.grade(v, target, truth)
        if z["failed"]:
            raise ValueError("Unrecognized compilation")
        direct = ordered.judge(
            v,
            v["operations"],
            baseline,
            desired,
            {"exact": z["exact"], "sewn": z["oriented"]},
        )
        return {
            **{m: z[m] for m in parent.FIELDS},
            "full": direct["full"],
            "exact_full": direct["exact_full"],
            "failed": 0,
        }

    initial = control["plans"]["joint"]
    start = one(initial)
    if any(start[m] != history["results"]["joint"][m] for m in parent.FIELDS):
        raise ValueError("Changed Joint")
    result = {"joint": {m: start[m] for m in (*FIELDS, "failed")}}
    grades = {}
    for name, plans in row["lists"].items():
        keys = [graph_key(v) for v in (initial, *plans) if "actions" in v]
        if len(plans) != 3 or len(set(keys)) != len(keys):
            raise ValueError("Repeated named graph")
        scores = [start, *map(one, plans)]
        grades[name] = scores[1:]
        result[name] = {m: max(x[m] for x in scores) for m in FIELDS}
        result[name]["failed"] = sum(x["failed"] for x in scores)
    missing = not history["results"]["any"]["incidence"]
    return {
        **{k: history[k] for k in ("group", "unseen", "novel")},
        "missing": missing,
        "novel_missing": bool(history["novel"] and missing),
        "results": result,
        "alternatives": grades,
    }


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
                    m: sum(r["results"][k][m] for r in sub) for m in (*FIELDS, "failed")
                },
            }
        for k in ("permuted", "ranked"):
            diff = [
                [r["results"]["linked"][m] - r["results"][k][m] for m in FIELDS]
                for r in sub
            ]
            pairs.extend(
                {"group": g, "control": k, **v}
                for v in parent.old.intervals(sub, FIELDS, diff)
            )
    gate = {}
    for ctrl in ("permuted", "ranked"):
        gate[ctrl] = int(
            t["all", "linked"]["incidence"] >= t["all", ctrl]["incidence"] + 5
            and t["all", "linked"]["full"] >= t["all", ctrl]["full"]
            and t["novel", "linked"]["incidence"] >= t["novel", ctrl]["incidence"]
        )
    gate["new"] = int(t["novel_missing", "linked"]["incidence"] > 0)
    return {
        "linked_layout_scores.csv": list(t.values()),
        "linked_layout_pairs.csv": pairs,
        "linked_layout_gate.csv": [{**gate, "advance": int(all(gate.values()))}],
    }


def run(root, paired, refs, archive, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    old = read(root / parent.old.STUDY / "protocol.json")
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or old["paired"] != cfg["paired"]
        or old["refs"] != digest(refs)
        or cfg["code"] != digest(Path(pred.__file__))
        or cfg["spec"] != digest(pred.SPEC)
        or cfg["archives"] != {pred.prior.STUDY: pred.CONTROL}
        or old["code"] != digest(Path(parent.old.__file__))
    ):
        raise ValueError("Inconsistent evaluation")
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "ordered": digest(check.SPEC),
        "paired": cfg["paired"],
        "refs": old["refs"],
        "archives": {
            pred.STUDY: archive,
            pred.prior.STUDY: pred.CONTROL,
            parent.old.STUDY: parent.SOURCE,
        },
        "modules": [
            digest(Path(m.__file__)) for m in (pred, grade, store, ordered, parent.old)
        ],
        "helpers": signature(
            (
                "grade_typed_links",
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
