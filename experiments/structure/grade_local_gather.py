"""Measure complete programs, matched gather hits and losses after blind voting."""

import argparse
import json
from pathlib import Path

from cluster_plan_rules import cluster
from predict_stitch_program import digest, read

from experiments.structure import grade_branch_axis as base
from experiments.structure import predict_local_gather as blind

STUDY = "ordered_gather_grade"
pred = blind.pred
prev = base.prev
grade = base.grade
SCORES = "full", "hits", "named", "correct"


def evaluate(items, sig, ref):
    out, gen, axis, original = items
    if any(
        out["input"][k] != sig[k] or original["input"][k] != sig[k]
        for k in blind.ARCHIVES
    ):
        raise ValueError("Unpaired")
    if axis["results"]["own"]["codes"]["median"] != out["codes"]["median"]:
        raise ValueError("Changed control")
    v = gen["plans"]["global"]
    target = grade.old.structure(json.loads(ref["geometry_text"]))
    truth = grade.expected(*grade.reference(ref))
    marks = prev.annotated(target, truth=truth)
    t = prev.rings(marks, True)
    selected = set()
    for flag, (a, b, _) in zip(out["variable"], prev.named(v)[1], strict=True):
        if flag:
            selected.add((a, b))
            selected.add((b, a))
    idx = [j for j, (a, b, _) in enumerate(target[1]) if (a, b) in selected]
    results = {}
    trace = {}
    for key in blind.ARMS:
        ops = out["codes"][key]
        r, z = prev.evaluate_plan({**v, "operations": ops}, target, truth, marks, t)
        if key == "median":
            if ops != v["operations"] or any(
                r[k] != u for k, u in original["results"]["own"]["median"].items()
            ):
                raise ValueError("Baseline disagreement")
            levels = [min(a, 3) for a in z]
            directed = r["direction"]
        if [min(a, 3) for a in z] != levels or r["direction"] != directed:
            raise ValueError("Changed directed stage")
        if any(
            p != q and (not f or not p or not q or p[:2] != q[:2] or p[0] != "gather")
            for p, q, f in zip(v["operations"], ops, out["variable"], strict=True)
        ):
            raise ValueError("Changed nonvariable operation")
        trace[key] = [int(z[j] == 4) for j in idx]
        results[key] = {
            **{k: r[k] for k in SCORES[:3]},
            "correct": sum(trace[key]),
            "changed": sum(a != b for a, b in zip(v["operations"], ops, strict=True)),
        }
        if (
            results[key]["correct"] - results["median"]["correct"]
            != r["hits"] - results["median"]["hits"]
        ):
            raise ValueError("Lost address")
    return {
        **{k: original[k] for k in ("group", "unseen", "novel", "new")},
        "variable": sum(out["variable"]),
        "matched": sum(levels[j] == 3 for j in idx),
        "directed": directed,
        "results": results,
        "trace": trace,
    }


def tables(rows):
    totals = {}
    effects = []
    for group, n in {**grade.SUPPORT, "new": 32}.items():
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Changed subset")
        for key in blind.ARMS:
            header = {"group": group, "policy": key, "n": n}
            totals[group, key] = {
                **header,
                **{
                    k: sum(r[k] for r in seq)
                    for k in ("directed", "variable", "matched")
                },
                **{
                    k: sum(r["results"][key][k] for r in seq)
                    for k in (*SCORES, "changed")
                },
            }
        for a, b in [("local", k) for k in blind.ARMS if k != "local"] + [
            ("prior", "median"),
            ("grid", "median"),
            ("reverse", "median"),
            ("shift", "median"),
        ]:
            delta = [
                [r["results"][a][k] - r["results"][b][k] for k in ("full", "correct")]
                for r in seq
            ]
            summary = cluster([r["group"] for r in seq], delta)
            for metric, info in zip(("full", "correct"), summary, strict=True):
                d = (
                    [z[0] for z in delta]
                    if metric == "full"
                    else [
                        x - y
                        for r in seq
                        for x, y in zip(r["trace"][a], r["trace"][b], strict=True)
                    ]
                )
                effects.append(
                    {
                        "group": group,
                        "arm": a,
                        "control": b,
                        "metric": metric,
                        "n": n,
                        "gain": d.count(1),
                        "loss": d.count(-1),
                        "clusters": info["groups"],
                        "delta": info["delta_ppm"],
                        "lo": info["lo_ppm"],
                        "hi": info["hi_ppm"],
                    }
                )

    def z(g, k, field="full"):
        return totals[g, k][field]

    flags = {
        "gain": int(z("all", "local") >= z("all", "median") + 5),
        "controls": int(z("all", "local") > max(z("all", "prior"), z("all", "shift"))),
        "named_hits": int(z("all", "local", "hits") >= z("all", "median", "hits")),
        "new": int(z("new", "local") > z("new", "median")),
        "unseen": int(z("unseen", "local") >= z("unseen", "median")),
    }
    return {
        "local_gather_scores.csv": list(totals.values()),
        "local_gather_pairs.csv": effects,
        "local_gather_gate.csv": [{**flags, "advance": int(all(flags.values()))}],
    }


def run(root, paired, refs, archive, full, published):
    cfg = read(root / blind.STUDY / "protocol.json")
    old = read(root / base.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(blind.__file__))
        or cfg["spec"] != digest(blind.fit.SPEC)
        or cfg["paired"] != digest(paired / "paired.json")
        or old["paired"] != cfg["paired"]
        or old["refs"] != digest(refs)
        or old["code"] != digest(Path(base.__file__))
    ):
        raise ValueError("Changed source")
    tag = {
        "archives": {
            blind.STUDY: archive,
            **blind.ARCHIVES,
            base.STUDY: "653c247be01e5b306d45e5734b56512be084d171c8823318a7462b55359cbc81",
        },
        "spec": cfg["spec"],
        "code": digest(Path(__file__)),
        "paired": cfg["paired"],
        "refs": old["refs"],
        "helpers": base.signature(
            (
                "audit_ordered_instructions",
                "grade_typed_links",
                "score_rule_recovery",
                "cluster_plan_rules",
            )
        ),
        "modules": [digest(Path(k.__file__)) for k in (prev, grade, blind)],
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
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
