"""Independently reconstruct panel role sequences from named endpoints and raw labels."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from predict_stitch_program import digest, read
from read_bundle_roles import emit

from experiments.structure import grade_count_prefix as grade
from experiments.structure import predict_physical_cycles as phys
from sewable.gen.train import target_of

pred = phys.ordered
store = pred.store
STUDY = "grade_panel_cycles"
VERSIONS = ("physical", "ordered")
TYPED = ("joint", "late", "counts")
PAIRS = tuple((a, b) for a in TYPED for b in ("shape", "height")) + (
    ("shape", "height"),
    ("joint", "late"),
    ("joint", "counts"),
)
METRICS = (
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
)
EXTRAS = (
    "limit",
    "infeasible",
    "dependency",
    "shape_bad",
    "role_bad",
    "bad_panels",
    "changed",
    "repaired",
    "same_counts",
    "different_counts",
    "same_plan",
    "edited_ops",
    "calls",
)
CHECKS = ("oriented", "directed", "full", "exact", "incidence")


def cycles(data, marks, ordered):
    sizes, seams = data
    by = {p: [] for p in sizes}
    for a, b, f in seams:
        for u, v in ((a, b), (b, a)):
            mate, flag, (kind, donor, _, _) = marks[u]
            if v != mate or f != flag:
                raise ValueError("Incorrect edge")
            role = (
                0
                if kind == "seam_equal"
                else (1 if kind == "ease" else 3) + int(not donor)
            )
            by[u[0]].append((u[1], u[0] == v[0], f, int(ordered and a > b), role))
    return {k: (k, sizes[k], tuple(sorted(v))) for k, v in by.items()}


def project(word):
    k, n, t = word
    return k, n, tuple(u[:-1] for u in t)


def inventory(data, paired):
    src = paired / "geometry.train.jsonl"
    if digest(src) != read(paired / "paired.json")["train"]["geometry"][
        "sha256"
    ] or any(
        digest(data / f) != read(data / "protocol.json")["files"][f]
        for f in ("program.npy", "shapes.npz")
    ):
        raise ValueError("Training drift")
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        offsets = z["offsets"]
    labels = np.load(data / "program.npy", allow_pickle=False)
    if len(offsets) != 10001 or offsets[-1] != len(labels):
        raise ValueError("Training size")
    slots = set()
    always = None
    books = {k: set() for k in VERSIONS}
    for (start, end), row in zip(pairwise(offsets), records(src), strict=True):
        d = grade.structure(json.loads(target_of(row)))
        sizes, seams = d
        slots.update(sizes)
        always = set(sizes) if always is None else always.intersection(sizes)
        pos = {}
        for p, n in sizes.items():
            pos[p] = start
            start += n + 1
        if start != end or row["split"] != "train":
            raise ValueError("Unaligned split")
        ops = []
        for a, b, _ in seams:
            p, i = min(a, b)
            c, r = labels[pos[p] + i]
            ops.append(emit((int(c), float(r)), 0))
        marks = grade.annotated(d, ops=ops)[1]
        for k in VERSIONS:
            books[k].update(cycles(d, marks, k == "ordered").values())
    out = {}
    for k, v in books.items():
        v.update((p, 0, ()) for p in slots - always)
        shape = {project(w) for w in v}
        out[k] = (slots, shape, v)
        print("independent", k, len(shape), len(v), flush=True)
    return out


def violations(book, d, marks, ordered):
    slots, shape, typed = book
    words = cycles(d, marks, ordered)
    for p in slots - words.keys():
        words[p] = (p, 0, ())
    return sum(project(w) not in shape for w in words.values()), sum(
        w not in typed for w in words.values()
    )


def quantity(p):
    return (len(p["slots"]), len(p["stitches"]))


def one(plan, target, truth, code, book, ordered, height, shape):
    s = grade.score({"plan": plan, "code": []}, target, truth, code)
    out = {m: s[m] for m in METRICS}
    out.update(dict.fromkeys(EXTRAS, 0))
    out["calls"] = plan["calls"]
    if not s["valid"]:
        k = plan["failure"]
        if k not in ("limit", "infeasible", "dependency"):
            raise ValueError("Unknown rejection")
        out[k] = 1
        return out
    d = grade.named(plan)
    marks = grade.annotated(d, ops=plan["operations"])[1]
    a, b = violations(book, d, marks, ordered)
    if (a, b) != (plan["unsigned_bad"], plan["typed_bad"]):
        raise ValueError("Cycle mismatch")
    out.update(
        shape_bad=int(a > 0),
        role_bad=int(b > 0),
        bad_panels=b,
        changed=int(height["actions"] != plan["actions"]),
        repaired=int(height["typed_bad"] > 0 and b == 0),
    )
    if "actions" in shape:
        same = plan["actions"] == shape["actions"]
        sameq = quantity(plan) == quantity(shape)
        out.update(
            same_counts=int(sameq),
            different_counts=int(not sameq),
            same_plan=int(same),
            edited_ops=int(same and plan["operations"] != shape["operations"]),
        )
    return out


def evaluate(items, sig, ref, books):
    first, second, history = items
    target = grade.structure(json.loads(ref["geometry_text"]))
    labels = grade.expected(*grade.reference(ref))
    truth = grade.rings(grade.annotated(target, truth=labels), True)
    true_marks = grade.annotated(target, truth=labels)[1]
    code = grade.counts(target, labels.values())
    result = {k: history[k] for k in ("unseen", "novel", "group")}
    for version, src in zip(VERSIONS, (first, second), strict=True):
        if history["input"][0] != src["input"]["height_draw"]:
            raise ValueError("Input drift")
        book = books[version]
        ordered = version == "ordered"
        plans = src["plans"]
        base = plans["height"]
        shape = plans["shape"]
        output = {
            k: one(plans[k], target, truth, code, book, ordered, base, shape)
            for k in pred.ARMS
        }
        for m in ("oriented", "exact", "incidence", "both"):
            if output["height"][m] != history["outputs"]["height"][m]:
                raise ValueError("Height drift")
        for k in TYPED:
            r = output[k]
            if (
                r["role_bad"]
                or (k == "late" and r["valid"] != r["same_plan"])
                or (k == "counts" and r["valid"] != r["same_counts"])
            ):
                raise ValueError("Wrong control")
        a, b = violations(book, target, true_marks, ordered)
        result[version] = {
            "outputs": output,
            "shape_support": int(a == 0),
            "typed_support": int(b == 0),
        }
    return result


def tables(rows):
    totals = {}
    pairs = []
    gate = []
    for g, n in grade.SIZES.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Population drift")
        for version in VERSIONS:
            data = [v[version]["outputs"] for v in seq]
            for arm in pred.ARMS:
                totals[version, g, arm] = {
                    "version": version,
                    "group": g,
                    "arm": arm,
                    "n": n,
                    **{k: sum(v[arm][k] for v in data) for k in METRICS + EXTRAS},
                    **{
                        k: sum(v[version][k] for v in seq)
                        for k in ("shape_support", "typed_support")
                    },
                }
            keys = [(a, b, m) for a, b in PAIRS for m in CHECKS]
            delta = [[v[a][m] - v[b][m] for a, b, m in keys] for v in data]
            stats = grade.cluster([r["group"] for r in seq], delta)
            for (a, b, m), d, t in zip(
                keys, zip(*delta, strict=True), stats, strict=True
            ):
                pairs.append(
                    {
                        "version": version,
                        "group": g,
                        "arm": a,
                        "control": b,
                        "metric": m,
                        "gain": d.count(1),
                        "loss": d.count(-1),
                        **{
                            k: t[k] for k in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    for v in VERSIONS:
        for a in TYPED:

            def excess(g, m, v=v, a=a):
                return totals[v, g, a][m] - max(
                    totals[v, g, b][m] for b in ("shape", "height")
                )

            f = excess("all", "full")
            u = excess("unseen", "full")
            s = excess("unseen", "oriented")
            gate.append(
                {
                    "version": v,
                    "arm": a,
                    "full": f,
                    "unseen_full": u,
                    "unseen_signed": s,
                    "advance": int(f >= 5 and min(u, s) >= 0),
                }
            )
    return {
        "panel_cycles_scores.csv": list(totals.values()),
        "panel_cycles_pairs.csv": pairs,
        "panel_cycles_gate.csv": gate,
    }


def run(root, paired, refs, data, physical, ordered, full, published):
    old = read(root / "height_grade/protocol.json")
    if old["paired"] != digest(paired / "paired.json") or old["refs"] != digest(refs):
        raise ValueError("Inputs drift")
    for m in (phys, pred):
        info = read(root / m.STUDY / "protocol.json")
        if (
            info["code"] != digest(Path(m.__file__))
            or info["spec"] != digest(m.SPEC)
            or info["paired"] != old["paired"]
            or info["archives"]["height_draw"] != pred.OLD
        ):
            raise ValueError("Bad model")
    tag = {
        "code": digest(Path(__file__)),
        "scorer": digest(Path(grade.__file__)),
        "paired": old["paired"],
        "refs": old["refs"],
        "data": digest(data / "protocol.json"),
        "archives": {
            phys.STUDY: physical,
            pred.STUDY: ordered,
            "height_grade": grade.OLD["height_grade"],
        },
        "helpers": pred.dec.signature(
            (
                "stitch_topology",
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "audit_sewn_order",
                "score_rule_recovery",
                "score_stitch_program",
                "read_bundle_roles",
                "cluster_plan_rules",
            )
        ),
    }
    books = inventory(data, paired)
    pop = grade.cohort(paired, refs)

    def process(i, items, sig):
        return evaluate(items, sig, pop[i - 1], books)

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        p.add_argument(k, type=Path)
    for k in ("physical", "ordered"):
        p.add_argument(k)
    for k in ("--full", "--published"):
        p.add_argument(k, action="store_true")
    run(**vars(p.parse_args()))
