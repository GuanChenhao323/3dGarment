"""Score count-conditioned candidates with independent signed sewing correspondences."""

import argparse
import json
from pathlib import Path

from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from audit_sewn_order import levels
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from stitch_topology import structure

from experiments.structure import predict_count_prefix as pred

store = pred.store
STUDY = "grade_count_prefix"
OLD = {
    "height_draw": "e4a19b6a382c77c54efde20bc9661718a384cc99b84e62bc4d29fe5a11145fab",
    "height_grade": "b2fbdc4f3a93795b56bc64eeedcfd40e244beb21aa37e10abcf151eaa4830a0f",
}
PAIRS = (("expanded", "triple"), ("five", "hidden"))
SIZES = {"all": 500, "unseen": 111, "novel": 42}
FIELDS = (
    "valid",
    "panels",
    "stitches",
    "both",
    "incidence",
    "sewn_order",
    "oriented",
    "exact",
    "kind",
    "directed",
    "full",
    "lookup_directed",
    "lookup_full",
    "real3",
    "real5",
    "hint3",
    "hint5",
    "follow3",
    "follow5",
    "hit3",
    "hit5",
    "hit_signed",
    "hit_directed",
    "hit_full",
)


def counts(data, ops):
    sizes, seams = data
    names = [v[0] for v in ops if v]
    return [
        len(sizes),
        len(seams),
        len({frozenset([u[0], v[0]]) for u, v, _ in seams if u[0] != v[0]}),
        names.count("ease"),
        names.count("gather"),
    ]


def score(entry, target, truth, true_code):
    plan, code = entry["plan"], entry["code"]
    r = dict.fromkeys(FIELDS, 0)
    for j in (3, 5):
        r["hint" + str(j)] = int(len(code) >= j and code[:j] == true_code[:j])
    if "actions" not in plan:
        if "failure" not in plan:
            raise ValueError("Missing failure")
        return r
    data = named(plan)
    actual = counts(data, plan["operations"])
    check = levels(data, target)
    r.update({k: check[k] for k in check if k in r})
    for j, k in enumerate(("panels", "stitches")):
        r[k] = int(actual[j] == true_code[j])
    for j in (3, 5):
        r["real" + str(j)] = int(actual[:j] == true_code[:j])
        r["follow" + str(j)] = int(len(code) >= j and code[:j] == actual[:j])
        r["hit" + str(j)] = r["hint" + str(j)] * r["follow" + str(j)]
    if r["both"]:
        for k, fields in (
            ("operations", ("kind", "directed", "full")),
            ("mode", ("lookup_directed", "lookup_full")),
        ):
            q = match(rings(annotated(data, ops=plan[k]), True), truth)
            if int(q >= 1) != r["oriented"]:
                raise ValueError("Signed structure mismatch")
            for j, m in enumerate(fields, 5 - len(fields)):
                r[m] = int(q >= j)
    for k, m in (("signed", "oriented"), ("directed", "directed"), ("full", "full")):
        r["hit_" + k] = r[m] * r["hint5"]
    if r["kind"] > r["real5"] or r["incidence"] > r["real3"]:
        raise ValueError("Inconsistent totals")
    return r


def evaluate(items, sig, ref, book):
    row, old, grade = items
    if grade["input"][0] != sig["height_draw"]:
        raise ValueError("Wrong historical drawing")
    target = structure(json.loads(ref["geometry_text"]))
    labels = expected(*reference(ref))
    truth = rings(annotated(target, truth=labels), True)
    true_code = counts(target, labels.values())
    entries = row["entries"]
    codes = [e["code"] for e in entries]
    address = row["address"]
    for k, n in pred.FIELDS.items():
        ids = address[k]
        if len(ids) != (4 if n else 1) or any(len(codes[t]) != n for t in ids):
            raise ValueError("Different budget")
    for a, b in PAIRS:
        if [codes[t][:3] for t in address[a]] != [codes[t] for t in address[b]]:
            raise ValueError("Different structural allocation")
    scores = [score(e, target, truth, true_code) for e in entries]
    outputs = {k: [scores[i] for i in ids] for k, ids in address.items()}
    height = score(
        {"plan": old["plans"]["height"], "code": []}, target, truth, true_code
    )
    if any(
        height[k] != grade["outputs"]["height"][k]
        for k in ("valid", "both", "oriented", "exact", "incidence")
    ):
        raise ValueError("Height drift")
    outputs["height"] = [height]
    return {
        **{k: grade[k] for k in ("group", "unseen", "novel")},
        "trained3": int(tuple(true_code[:3]) in book[3]),
        "trained5": int(tuple(true_code) in book[5]),
        "outputs": outputs,
    }


def reduce_list(candidates, n):
    return {k: max(v[k] for v in candidates[:n]) for k in FIELDS}


def difference(x, y, m):
    d = x[m] - y[m]
    return d, int(x["oriented"] == y["oriented"] == 1)


def gate(full, unseen_directed, unseen_order, n):
    return int(full >= 5 and unseen_order >= 0 and (n == 1 or unseen_directed >= 2))


def tables(rows):
    totals = {}
    pairs = []
    decisions = []
    for group, size in SIZES.items():
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != size:
            raise ValueError("Changed cohort")
        for n in (1, 4):
            arms = (*pred.ARMS, "empty", "height") if n == 1 else pred.ARMS
            data = [{k: reduce_list(r["outputs"][k], n) for k in arms} for r in seq]
            for k in arms:
                totals[group, n, k] = {
                    "group": group,
                    "n": size,
                    "budget": n,
                    "arm": k,
                    **{m: sum(v[k][m] for v in data) for m in FIELDS},
                    **{m: sum(v[m] for v in seq) for m in ("trained3", "trained5")},
                }
            keys = [
                (a, b, m)
                for a, b in PAIRS
                for m in (
                    "both",
                    "incidence",
                    "oriented",
                    "exact",
                    "kind",
                    "directed",
                    "full",
                    "lookup_full",
                )
            ]
            changes = [[difference(v[a], v[b], m) for a, b, m in keys] for v in data]
            stats = cluster(
                [r["group"] for r in seq], [[d for d, s in r] for r in changes]
            )
            for (a, b, m), col, t in zip(
                keys, zip(*changes, strict=True), stats, strict=True
            ):
                pairs.append(
                    {
                        "group": group,
                        "budget": n,
                        "arm": a,
                        "control": b,
                        "metric": m,
                        "gain": sum(d > 0 for d, s in col),
                        "loss": sum(d < 0 for d, s in col),
                        "shared": sum(s for d, s in col),
                        "shared_gain": col.count((1, 1)),
                        "shared_loss": col.count((-1, 1)),
                        **{
                            f: t[f]
                            for f in (
                                "groups",
                                "positive",
                                "negative",
                                "delta_ppm",
                                "lo_ppm",
                                "hi_ppm",
                            )
                        },
                    }
                )
    for n in (1, 4):
        for a, b in PAIRS:

            def delta(g, m, n=n, a=a, b=b):
                return totals[g, n, a][m] - totals[g, n, b][m]

            d = [
                delta("all", "full"),
                delta("unseen", "directed"),
                delta("unseen", "oriented"),
            ]
            decisions.append(
                {
                    "budget": n,
                    "arm": a,
                    "control": b,
                    "full": d[0],
                    "unseen_directed": d[1],
                    "unseen_order": d[2],
                    "advance": gate(*d, n),
                }
            )
    return {
        "count_prefix_scores.csv": list(totals.values()),
        "count_prefix_pairs.csv": pairs,
        "count_prefix_gate.csv": decisions,
    }


def run(root, paired, refs, receipt, full, published):
    meta = read(root / pred.STUDY / "protocol.json")
    old = read(root / "height_grade/protocol.json")
    trained = root / pred.train.STUDY / "all/done.json"
    if not (
        old["paired"] == meta["paired"] == digest(paired / "paired.json")
        and old["refs"] == digest(refs)
        and meta["code"] == digest(Path(pred.__file__))
        and meta["spec"] == digest(pred.train.SPEC)
        and meta["trained"] == digest(trained)
    ):
        raise ValueError("Wrong inputs")
    classes = read(trained)["classes"]
    book = {n: {tuple(c[:n]) for c in classes} for n in (3, 5)}
    pop = list(cohort(paired, refs))
    tag = {
        "code": digest(Path(__file__)),
        "spec": meta["spec"],
        "archives": {pred.STUDY: receipt, **OLD},
        "refs": old["refs"],
        "paired": meta["paired"],
        "helpers": pred.dec.signature(
            (
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "audit_sewn_order",
                "score_rule_recovery",
                "stitch_topology",
                "cluster_plan_rules",
                "score_stitch_program",
                "score_coupled_images",
            )
        ),
    }

    def process(i, items, sig):
        return evaluate(items, sig, pop[i - 1], book)

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    for k in ("--full", "--published"):
        p.add_argument(k, action="store_true")
    run(**vars(p.parse_args()))
