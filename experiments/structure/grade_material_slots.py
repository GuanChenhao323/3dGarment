"""Separate material value supply, role selection and assignment from autonomous recovery."""

import argparse
import json
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from plan_conditional_links import private
from predict_stitch_program import digest, read
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure

from experiments.structure import evaluate_walk as base
from experiments.structure import material_slots as model
from experiments.structure import predict_material_slots as predict
from experiments.structure import sewn_addresses as core
from experiments.structure import two_material_values as two
from experiments.structure.study_merge_stars import index

SEAL = "5481d4f7b1fc8d0352bf1ab233e0d8426e00a28229819ebf5617f25c0604eab8"
METRICS = ("kind", "direction", "full", "supply", "role_fixed")


def restricted(original, assigned):
    result = {"ordinal": [], "port_whole": []}
    for a, b, x in zip(
        original["ordinal"], original["port_whole"], assigned, strict=True
    ):
        ok = [v for v in (a, b) if (v[:2] if v else 0) == (x[:2] if x else 0)]
        if not ok:
            raise ValueError("Novel role")
        result["ordinal"].append(ok[0])
        result["port_whole"].append(ok[-1])
    return result


def possible(problem, slots):
    if problem is None:
        return 0
    n, edges, terms = problem
    bits = 0
    for i, t in enumerate(terms):
        if any(core.quality((k, t[1], value, None), t) == 4 for k, value in slots):
            bits |= 1 << i
    return int(two.feasible(n, edges, bits))


def changes(v, original):
    different = sum(x != y for x, y in zip(v["ops"], original, strict=True))
    bound = [b for b in v["binding"] if b >= 0]
    return {
        "changes": different,
        "affected": int(different > 0),
        "slots": len(v["slots"]),
        "assigned": len(bound),
        "shared": int(len(bound) > len(v["slots"])),
        "two": int(len(v["slots"]) == 2),
    }


def supplied(g, r):
    target = core.labels(g)
    stitches = core.structure(g)[1]
    y = {}
    for m, v in r["results"].items():
        if m == "port":
            continue
        levels = []
        hits = []
        for op, before, (u, _, _) in zip(
            v["ops"], r["results"]["ordinal"]["ops"], stitches, strict=True
        ):
            truth = target[1][u][2]

            def q(a, t=truth):
                label = (
                    (a[0], a[1] == 0, a[2], None)
                    if a
                    else ("seam_equal", False, None, None)
                )
                return core.quality(label, t)

            levels.append(q(op))
            pool = [before] + [
                [k, before[1], z] for k, z in v["slots"] if before and k == before[0]
            ]
            hits.append(max(q(a) for a in pool))
        z = changes(v, r["results"]["ordinal"]["ops"])
        for j, k in enumerate(METRICS[:3], 2):
            z[k] = int(min(levels) >= j)
            z[k + "_hits"] = sum(a >= j for a in levels)
        z["supply"] = z["role_fixed"] = int(min(hits) == 4)
        z["supply_hits"] = sum(a == 4 for a in hits)
        if z["full"] > z["supply"] or z["direction"] < z["supply"]:
            raise ValueError("Coverage mismatch")
        y[m] = z
    return y


def generated(graph, commands, r, target, old, oracle):
    shape = core.structure(graph)
    ref = core.rings(target, True)
    original = two.allowed(shape, commands, target)
    allowed = {}
    results = {}
    for m in model.MODES:
        v = r["results"][m]
        score = core.match(core.rings(core.annotated(shape, ops=v["ops"]), True), ref)
        if (
            m in ("ordinal", "port")
            and score != old["levels"]["ordinal" if m == "ordinal" else "port_whole"]
        ):
            raise ValueError("Original score drift")
        z = changes(v, commands["ordinal"])
        z.update({k: int(score >= j) for j, k in enumerate(METRICS[:3], 2)})
        selected = restricted(commands, v["ops"])
        key = json.dumps(selected)
        if key not in allowed:
            allowed[key] = two.allowed(shape, selected, target)
        z["role_fixed"] = possible(allowed[key], v["slots"])
        z["supply"] = possible(original, v["slots"])
        if (
            not z["full"] <= z["role_fixed"] <= z["supply"]
            or z["role_fixed"] > z["direction"]
        ):
            raise ValueError("Oracle ordering")
        if len(v["slots"]) <= 2 and z["supply"] > int(bool(oracle["sets"])):
            raise ValueError("Two-slot bound exceeded")
        results[m] = z
    if results["ordinal"]["supply"] != int(
        bool(oracle["sets"] and "zero" in oracle["sets"])
    ):
        raise ValueError("Offer replay")
    return results


def stream(root, paired, refs, split, folder, count):
    files = read(folder / "all/done.json")["files"]
    if split == "development":
        truth = cohort(paired, refs)
        prev = root / "cross_draft_fields/grade"
        grades = index(prev, two.choice.GRADE)
        upper = root / "two_material_values"
        cap = index(upper, SEAL)
        if read(prev / "protocol.json")["refs"] != digest(refs):
            raise ValueError("Reference drift")
        rows = predict.queries(paired, root, split, count)
    else:
        n = predict.SETS[split][0]
        rows = (
            (j - n, key, g, None)
            for j, key, g in base.rows(paired, "program", n, n + count)
        )
    for i, key, g, commands in rows:
        r = checked(folder, files, i)
        name = f"case_{i:03d}.json"
        if r["input"] != key or r["graph"] != base.fingerprint(predict.shell(g)):
            raise ValueError("Graph or input changed")
        item = {
            "rank": i,
            "input": files[name],
            "seams": len(g["stitches"]),
            "supported": r["supported"],
        }
        if split == "development":
            old = checked(prev, grades, i)
            oracle = checked(upper, cap, i)
            if old["input"] != key:
                raise ValueError("Paired command mismatch")
            item.update({k: old[k] for k in ("group", "unseen", "novel")})
            ref = truth[i - 1]
            target = core.annotated(
                structure(json.loads(ref["geometry_text"])),
                truth=expected(*reference(ref)),
            )
            item["scores"] = generated(g, commands, r, target, old, oracle)
            item["order"] = int(old["levels"]["ordinal"] > 0)
            item["capacity"] = int(bool(oracle["sets"]))
        else:
            item["scores"] = supplied(g, r)
        yield item


def tables(rows, split):
    if split == "smoke":
        return {}
    dev = split == "development"
    totals = []
    pairs = []
    results = {}
    for tag, n in (SUPPORT if dev else {"train": 2000}).items():
        sub = [r for r in rows if tag in ("all", "train") or r[tag]]
        if len(sub) != n:
            raise ValueError("Missing ranks")
        marks = {}
        for m in model.MODES:
            if m == "port" and not dev:
                continue
            stats = [r["scores"][m] for r in sub]
            rec = {
                "support": tag,
                "method": m,
                "n": n,
                "seams": sum(r["seams"] for r in sub),
                "supported": sum(r["supported"] for r in sub),
            }
            if dev:
                rec["order"] = sum(r["order"] for r in sub)
                rec["capacity"] = sum(r["capacity"] for r in sub)
            rec.update({k: sum(s[k] for s in stats) for k in sorted(stats[0])})
            totals.append(rec)
            results[tag, m] = rec
            marks[m] = np.array([[v[k] for k in METRICS] for v in stats])
        for ref, baseline in marks.items():
            if ref == "adaptive":
                continue
            delta = marks["adaptive"] - baseline
            bounds = (
                cluster([r["group"] for r in sub], delta)
                if dev
                else [{}] * len(METRICS)
            )
            for k, d, c in zip(METRICS, delta.T, bounds, strict=True):
                z = {
                    "support": tag,
                    "baseline": ref,
                    "metric": k,
                    "gain": int((d > 0).sum()),
                    "loss": int((d < 0).sum()),
                }
                if dev:
                    z.update(
                        {j: c[j] for j in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")}
                    )
                pairs.append(z)
    if not dev:
        return {"slotlearntrain_counts.csv": totals, "slotlearntrain_pairs.csv": pairs}
    x = results["all", "adaptive"]
    b = results["all", "ordinal"]
    if [b[k] for k in ("order", "direction", "full", "supply", "capacity")] != [
        301,
        168,
        110,
        118,
        189,
    ]:
        raise ValueError("Baseline mismatch")
    draw = (
        x["full"] >= b["full"] + 3
        and all(x["full"] > results["all", m]["full"] for m in ("select", "rotation"))
        and all(
            results[t, "adaptive"]["full"] >= results[t, "ordinal"]["full"]
            for t in ("unseen", "novel")
        )
    )
    typed = all(x["full"] > results["all", m]["full"] for m in ("eg", "gg"))
    gate = {
        "draw": int(draw),
        "adaptive_over_fixed": int(typed),
        "learn_supply": int(x["supply"] - b["supply"] < 10),
    }
    return {
        "slotlearn_counts.csv": totals,
        "slotlearn_pairs.csv": pairs,
        "slotlearn_gate.csv": [gate],
    }


def run(root, paired, features, split, refs, first, published):
    private(root)
    if (split == "development") != (refs is not None):
        raise ValueError("Invalid reference access")
    study = root / predict.STUDY / split
    folder = study / "predict"
    base.check(folder, "all")
    if read(folder / "protocol.json") != predict.stamp(paired, features, split):
        raise ValueError("Plan drift")
    n = predict.SETS[split][1]
    if len(read(folder / "all/done.json")["files"]) != n:
        raise ValueError("Incomplete predictions")
    meta = {
        "code": digest(Path(__file__)),
        "pred": digest(folder / "all/done.json"),
        "refs": digest(refs) if refs else None,
        "helpers": signature(
            (
                "score_coupled_images",
                "cluster_plan_rules",
                "audit_ordered_instructions",
                "score_stitch_program",
                "score_rule_recovery",
                "stitch_topology",
            )
        ),
        "implementation": digest(Path(two.__file__)),
        "oracle": SEAL,
        "grades": two.choice.GRADE,
    }
    predict.archive(
        study / "grade",
        split,
        first,
        published,
        meta,
        stream(root, paired, refs, split, folder, 8 if first else n),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "features"):
        p.add_argument(k, type=Path)
    p.add_argument("split", choices=predict.SETS)
    p.add_argument("--refs", type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
