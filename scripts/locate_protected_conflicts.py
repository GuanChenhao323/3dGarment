"""Explain when a satisfied predicted rule forbids the independently required garment."""

import argparse
from pathlib import Path

from audit_gather_conflicts import merge
from bound_seam_acceptance import within
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_inverse_gather import prior
from predict_seam_hits import policy
from predict_stitch_program import digest, record_json
from probe_free_boundary import radius
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand

ARMS = ("independent", "within")
KINDS = ("amount", "side", "missed_gather", "extra_gather", "ease", "same")


def kind(t, v):
    if t[0] == "ease":
        return "ease"
    if t[0] != v[0]:
        return "missed_gather" if t[0] == "gather" else "extra_gather"
    if t[0] == "seam_equal":
        return "same"
    if tuple(t[1]) != tuple(v[1]):
        return "side"
    return "amount" if t[3] != v[3] else "same"


def investigate(p, q, truth, ops, expected):
    lookup = {pair(*t[1:3]): t for t in truth}
    if len(lookup) != len(truth) or set(lookup) != {pair(*v[1:3]) for v in ops}:
        raise ValueError("Wrong addresses")
    kept = [i for i, t in enumerate(ops) if residual(q, t) <= 3]
    tests = {}
    for k in ("seam_equal", "gather", "all"):
        tests[k] = radius(
            p,
            merge(truth, [ops[i] for i in kept if k == "all" or ops[i][0] == k]),
            True,
        )
    if within(tests["all"]) != bool(expected) or expected > min(
        within(tests[k]) for k in ("seam_equal", "gather")
    ):
        raise ValueError("Wrong protected grade")
    detail = []
    for i in kept:
        v = ops[i]
        t = lookup[pair(*v[1:3])]
        label = kind(t, v)
        item = {"i": i, "kind": label, "status": "compatible"}
        if not within(tests[v[0]]) and label != "same":
            item["full"] = radius(p, merge(truth, [v]), True)
            if not within(item["full"]):
                item["pair"] = radius(p, [t, v], True)
                item["status"] = "context" if within(item["pair"]) else "direct"
        detail.append(item)
    cats = {v["status"] for v in detail}
    if expected and cats - {"compatible"}:
        raise ValueError("Nonmonotone feasibility")
    reason = (
        "ok"
        if expected
        else "direct"
        if "direct" in cats
        else "context"
        if "context" in cats
        else "joint"
    )
    return {"tests": tests, "items": detail, "reason": reason}


def summarize(rows):
    table = []
    details = []
    for m in ARMS:
        trials = [r[m] for r in rows if m in r]
        meta = {"method": m, "n": len(rows), "designs": len(trials)}
        table.append(
            {
                **meta,
                **{
                    k: sum(r["reason"] == k for r in trials)
                    for k in ("ok", "direct", "context", "joint")
                },
                **{
                    k: sum(within(r["tests"][k]) for r in trials)
                    for k in ("seam_equal", "gather")
                },
            }
        )
        for label in KINDS:
            for status in ("direct", "context", "compatible"):
                counts = [
                    sum(
                        v["kind"] == label and v["status"] == status for v in r["items"]
                    )
                    for r in trials
                ]
                details.append(
                    {
                        **meta,
                        "scope": label,
                        "subset": status,
                        "seams": sum(counts),
                        "affected": sum(x > 0 for x in counts),
                    }
                )
    return {"summary.csv": table, "details.csv": details}


def run(base, baseline, pred, grade, gate, out, first):
    part = "first" if first else "all"
    _, bf = prior(base)
    _, gf = inputs(baseline, "all", "grade_receiver")
    _, pf = inputs(pred, part, "predict_gather_contrast")
    gm, cf = inputs(grade, part, "grade_gather_contrast")
    am, af = inputs(gate, part, "bound_seam_acceptance")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or am["grade"] != digest(grade / "protocol.json")
        or gm["baseline"] != digest(baseline / "all/done.json")
        or gm["pred"] != digest(pred / "protocol.json")
    ):
        raise ValueError("Wrong input")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "bound_seam_acceptance",
                    "predict_seam_hits",
                    "free_boundary_lengths",
                    "probe_free_boundary",
                )
            ),
            "gate": digest(gate / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {"source": stamp, "gate": digest(gate / part / "done.json")},
    )
    files = {}
    rows = []
    for i in range(1, 9 if first else 501):
        path = out / f"case_{i:03d}.json"
        key = path.name
        g = checked(gate, af, i)
        data = {"source": stamp, "rank": i, "input": af[key]}
        if g["ref"]:
            d, old, s, c = [
                checked(root, seal, i)
                for root, seal in ((base, bf), (baseline, gf), (pred, pf), (grade, cf))
            ]
            if (
                not old["input"] == s["base"] == bf[key]
                or c["input"] != pf[key]
                or g["input"] != cf[key]
            ):
                raise ValueError("Unpaired")
            obj = d["independent"]["drawing"]["geometry"]
            p = parse_output(compact(obj), "geometry")[0]
            truth = old["proof"]["independent"]["initial"]["ops"]
            for m in ARMS:
                codes, ev = policy(d, s, m)
                q = restore(p, **ev["step"])
                data[m] = investigate(
                    p, q, truth, expand(obj, codes), g["by"][m]["protected"]
                )
        record_json(path, data)
        files[key] = digest(path)
        rows.append(data)
    finish(out, part, files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "baseline", "pred", "grade", "gate", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
