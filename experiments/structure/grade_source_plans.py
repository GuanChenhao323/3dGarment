"""Grade selected layouts and check named support within the sealed source lists."""

import argparse
import json
from pathlib import Path

from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_height_routing as grade
from experiments.structure import local_parent_support as capacity
from experiments.structure import predict_source_plans as pred

model = pred.model
STUDY = "grade_selected_sources"
SUPPORT = "871f35b090f0c2fb11d05c5956fa4c53cf7cf1a40b5e41edec348fdafd039bf3"
ORDER = "ca098288903a74c1ef9c07ce9176fa459f8ec3f7762841c2334e76273765f2d8"
ARMS = (*pred.ARMS, "height")
METRICS = (
    "both",
    "incidence",
    "oriented",
    "exact",
    "complete",
    "named",
    "kind",
    "direction",
    "full",
)
LEVELS = tuple(model.LEVEL)


def available(lib, ref, truth, lists, old):
    rows, groups, _, _ = lib
    required = model.reference_layout(json.loads(ref["geometry_text"]))
    wants = {k: {} for k in LEVELS}
    recipes = {}
    for k, v in required.items():
        req = [truth[1][k[0], a][2] for a, _, _ in v] if len(k) == 2 else []
        masks, recipes[k] = model.support(groups.get((k, model.norm(k, v)), ()), k, req)
        for key, m in masks.items():
            wants[key][k] = m
    out = {}
    target = rings(truth, False)
    for arm, donors in lists.items():
        ids = [i - 1 for i in donors]
        if len(set(ids)) != (2 if arm == "prefix" else 4) or not all(
            0 <= i < len(rows) for i in ids
        ):
            raise ValueError("Invalid source list")
        out[arm] = {}
        for policy, needs in wants.items():
            if all(needs.values()) != bool(old[policy]):
                raise ValueError("Changed unrestricted support")
            if all(b & model.pc.bits(ids) for b in needs.values()):
                take = {
                    k: next(i for i in ids if b & (1 << i)) for k, b in needs.items()
                }
                out[arm][policy] = model.verify(
                    policy,
                    sorted(set(take.values())),
                    take,
                    rows,
                    required,
                    recipes,
                    target,
                )
    return out


def evaluate(lib, items, sig, ref):
    generated, base, orig, previous = items
    if (
        generated["input"][pred.base.STUDY] != sig[pred.base.STUDY]
        or previous["input"][pred.base.STUDY] != sig[pred.base.STUDY]
        or previous["novel"] != orig["novel"]
    ):
        raise ValueError("Changed identity")
    target = model.structure(json.loads(ref["geometry_text"]))
    truth = model.expected(*model.reference(ref))
    marks = annotated(target, truth=truth)
    t = rings(marks, True)
    outputs = {}
    choices = generated["choices"]
    if (
        choices["prefix"] != choices["greedy"][:2]
        or choices["top"][0] != choices["greedy"][0]
    ):
        raise ValueError("Changed selection")
    for k, plan in {**generated["plans"], "height": base["plans"]["height"]}.items():
        x = grade.grade(
            {**plan, "mode": plan.get("copy", plan.get("operations", []))},
            target,
            truth,
        )
        a, b = [
            match(rings(annotated(named(plan), ops=plan[label]), True), t)
            if x["valid"]
            else 0
            for label in ("operations", "copy" if k != "height" else "operations")
        ]
        if (a > 0) != bool(x["oriented"]) or min(a, 3) != min(b, 3):
            raise ValueError("Different layout or roles")
        result = {
            j: x[j]
            for j in (
                "valid",
                "panels",
                "stitches",
                "both",
                "incidence",
                "oriented",
                "exact",
                "complete",
                "named",
                "target",
                "pred",
                "match",
                "hits",
            )
        }
        result.update(kind=int(a >= 2), direction=int(a >= 3), full=int(a == 4))
        if k == "height":
            if any(
                result[j] != previous["order"][k][j]
                for j in (
                    "both",
                    "incidence",
                    "oriented",
                    "kind",
                    "direction",
                    "full",
                    "named",
                )
            ):
                raise ValueError("Height baseline drift")
        else:
            ids = {v[2] for v in plan.get("suppliers", [])}
            if not ids.issubset(choices[k]) or bool(ids) != bool(x["valid"]):
                raise ValueError("Missing supplier")
            result.update(
                copy_full=int(b == 4),
                copy_named=x["mode_named"],
                copy_hits=x["mode_hits"],
                used=len(ids),
            )
        outputs[k] = result
    proof = available(lib, ref, marks, choices, orig["result"])
    return {
        **{k: previous[k] for k in ("novel", "unseen", "group")},
        "results": outputs,
        "support": proof,
    }


def decision(t, counts):
    x = t["novel", "greedy"]["oriented"]
    a, h = t["all", "greedy"], t["all", "height"]
    flags = {
        "novel": int(x >= t["novel", "height"]["oriented"] + 3),
        "others": int(x > max(t["novel", m]["oriented"] for m in ("top", "prefix"))),
        "all": int(a["oriented"] >= h["oriented"] - 5),
        "programs": int(a["full"] >= h["full"] - 2),
    }
    return {
        **flags,
        "advance": int(all(flags.values())),
        "diagnose": int(counts["novel", "greedy"]["shared"] < 15),
    }


def tables(rows):
    totals = {}
    copies = []
    capacities = {}
    pairs = []
    for g, n in grade.SUPPORT.items():
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Changed cohort")
        for m in ARMS:
            r = [v["results"][m] for v in seq]
            header = {"group": g, "arm": m, "n": n}
            keys = seq[0]["results"]["height"]
            totals[g, m] = {**header, **{k: sum(v[k] for v in r) for k in keys}}
            if m != "height":
                copies.append(
                    {
                        **header,
                        **{
                            k: sum(v[k] for v in r)
                            for k in ("used", "copy_hits", "copy_named", "copy_full")
                        },
                        "gain": sum(v["copy_full"] > v["full"] for v in r),
                        "loss": sum(v["copy_full"] < v["full"] for v in r),
                    }
                )
                capacities[g, m] = {
                    **header,
                    **{j: sum(j in v["support"][m] for v in seq) for j in LEVELS},
                }
            if m == "greedy":
                continue
            delta = [
                [v["results"]["greedy"][k] - v["results"][m][k] for k in METRICS]
                for v in seq
            ]
            for k, values, z in zip(
                METRICS,
                zip(*delta, strict=True),
                cluster([v["group"] for v in seq], delta),
                strict=True,
            ):
                pairs.append(
                    {
                        "group": g,
                        "control": m,
                        "metric": k,
                        "gain": values.count(1),
                        "loss": values.count(-1),
                        "groups": z["groups"],
                        "delta": z["delta_ppm"],
                        "lo": z["lo_ppm"],
                        "hi": z["hi_ppm"],
                    }
                )
    return {
        "selected_scores.csv": list(totals.values()),
        "selected_copies.csv": copies,
        "selected_support.csv": list(capacities.values()),
        "selected_pairs.csv": pairs,
        "selected_plan_gate.csv": [decision(totals, capacities)],
    }


def run(data, root, paired, refs, archive, full, published):
    src = read(root / pred.STUDY / "protocol.json")
    cap = read(root / capacity.STUDY / "protocol.json")
    if (
        src["paired"] != cap["paired"]
        or cap["paired"] != digest(paired / "paired.json")
        or cap["refs"] != digest(refs)
        or src["code"] != digest(Path(pred.__file__))
        or src["spec"] != digest(pred.SPEC)
    ):
        raise ValueError("Unmatched inputs")
    path = root / "typed_fit/all/done.json"
    if (
        digest(path) != src["bank"]
        or digest(root / "height_fit/all/done.json") != src["fit"]
    ):
        raise ValueError("Training drift")
    lib = model.training(
        data,
        paired,
        read(path),
        src["paired"],
        read(root / "height_fit/all/done.json")["bands"],
    )
    tag = {
        "archives": {
            pred.STUDY: archive,
            pred.base.STUDY: pred.HEIGHT,
            capacity.STUDY: SUPPORT,
            "composition_order": ORDER,
        },
        "spec": src["spec"],
        "paired": src["paired"],
        "refs": cap["refs"],
        "code": digest(Path(__file__)),
        "modules": [digest(Path(m.__file__)) for m in (model, pred, grade)],
        "helpers": signature(
            (
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "grade_typed_links",
                "score_rule_recovery",
                "cluster_plan_rules",
            )
        ),
    }
    if full:
        pred.store.old.base.check(root / STUDY, "first")
    pop = pred.store.old.cohort(paired, refs)
    pred.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(lib, items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
