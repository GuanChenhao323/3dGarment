"""Compare blind 64-source decodes, then diagnose types under a supplied named layout."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, match, rings
from audit_realized_graphs import named
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_source_plans as old
from experiments.structure import predict_wide_source as wide

pred, model, grade = old.pred, old.model, old.grade
STUDY = "grade_wide_source"
SHORT = "e6c835182bee450decbe64c7f27e8f75530239273f4b5e73da42962902ce3ccb"
DEPTH = "a8c7bfb5a0b311c2d870f28e842136f37bc0b5f8f08f552cd8768e95a1a8127f"
ARMS = ("greedy64", "top64", "greedy", "top", "height")
STEPS = (
    "valid",
    "panels",
    "both",
    "incidence",
    "oriented",
    "kind",
    "direction",
    "full",
)


def forced(ctx, lib, logits, ids, required, marks, depth):
    # Filtering depends only on the specified layout and offered rows.
    # The operation labels enter verification and the error counts below.
    ids = [i - 1 for i in ids]
    donor = {}
    for i in ids:
        for t in ctx.matrix[i].indices:
            donor.setdefault(int(t), i)
    take = {}
    recipes = {}
    confusion = []
    roles = True
    medians = True
    for g, (k, options) in enumerate(
        zip(ctx.decoder.keys, ctx.decoder.vocab, strict=True)
    ):
        if k not in required:
            continue
        target = model.norm(k, required[k])
        best = -np.inf
        winner = None
        for j, v in enumerate(options[1:], 1):
            if model.norm(k, v) != target:
                continue
            lo, hi = ctx.starts[
                ctx.decoder.offsets[g] + j : ctx.decoder.offsets[g] + j + 2
            ]
            indices = [t for t in range(lo, hi) if t in donor]
            if not indices:
                continue
            scores = logits[indices]
            pooled = np.logaddexp.reduce(scores)
            if pooled > best:
                best = pooled
                winner = donor[indices[int(np.argmax(scores))]]
        if winner is None:
            raise ValueError("Lost matching decision")
        take[k] = winner
        if len(k) == 1:
            continue
        req = [marks[1][k[0], a][2] for a, _, _ in required[k]]
        masks, recipes[k] = model.support(lib[1][k, target], k, req)
        roles &= bool(masks["role"] & model.pc.bits(ids))
        medians &= bool(masks["median"] & model.pc.bits(ids))
        [(v, s, med)] = [
            (v, s, med) for m, v, s, med, _ in recipes[k] if m & (1 << winner)
        ]
        for (a, b, f), t, r, q in zip(v, s.types, med, req, strict=True):
            p = model.mark(t, r, f // 2)
            confusion.append([q[0], p[0], model.quality(p, q)])
    if roles != (depth["role"] <= 64) or medians != (depth["median"] <= 64):
        raise ValueError("Changed named support")
    proof = model.verify(
        "structure",
        sorted(set(take.values())),
        take,
        lib[0],
        required,
        recipes,
        rings(marks, False),
    )
    level = proof["score"]
    if (
        min(x[2] for x in confusion) != level
        or (level >= 3 and not roles)
        or (level == 4 and not medians)
    ):
        raise ValueError("Different named audit")
    return {
        "proof": proof,
        "role": int(roles),
        "median": int(medians),
        "seams": confusion,
    }


def evaluate(ctx, lib, items, sig, ref):
    generated, previous, depth = items
    if (
        generated["input"][pred.STUDY] != previous["input"][pred.STUDY]
        or previous["novel"] != depth["novel"]
        or depth["input"][old.STUDY] != sig[old.STUDY]
    ):
        raise ValueError("Changed parent")
    obj = json.loads(ref["geometry_text"])
    target = model.structure(obj)
    truth = model.expected(*model.reference(ref))
    marks = annotated(target, truth=truth)
    t = rings(marks, True)
    outputs = {k: previous["results"][k] for k in ("greedy", "top", "height")}
    diagnostics = {}
    for k, plan in generated["plans"].items():
        choices = generated["choices"][k]
        x = grade.grade(
            {**plan, "mode": plan.get("copy", plan.get("operations", []))},
            target,
            truth,
        )
        a, b = [
            match(rings(annotated(named(plan), ops=plan[label]), True), t)
            if x["valid"]
            else 0
            for label in ("operations", "copy")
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
        ids = {v[2] for v in plan.get("suppliers", [])}
        if not ids.issubset(choices) or bool(ids) != bool(x["valid"]):
            raise ValueError("Missing supplier")
        result.update(
            copy_full=int(b == 4),
            copy_named=x["mode_named"],
            copy_hits=x["mode_hits"],
            used=len(ids),
        )
        outputs[k + "64"] = result
        if previous["novel"]:
            d = depth["lists"][k]
            if d["sources"] != choices:
                raise ValueError("List changed")
            if d["depth"]["structure"] <= 64:
                diagnostics[k + "64"] = forced(
                    ctx,
                    lib,
                    np.asarray(generated["logits"]),
                    choices,
                    model.reference_layout(obj),
                    marks,
                    d["depth"],
                )
    return {
        **{k: previous[k] for k in ("novel", "unseen", "group")},
        "results": outputs,
        "forced": diagnostics,
        "supported": int(
            depth["novel"] and depth["lists"]["greedy"]["depth"]["shared"] <= 64
        ),
    }


def decision(t):
    x = t["novel", "greedy64"]
    a, h = t["all", "greedy64"], t["all", "height"]
    flags = {
        "novel": int(x["oriented"] >= t["novel", "height"]["oriented"] + 3),
        "others": int(
            x["oriented"] > max(t["novel", m]["oriented"] for m in ("top64", "greedy"))
        ),
        "roles": int(
            x["direction"]
            > max(t["novel", m]["direction"] for m in ("height", "greedy"))
        ),
        "all": int(a["oriented"] >= h["oriented"] - 5),
        "programs": int(a["full"] >= h["full"] - 2),
    }
    return {**flags, "advance": int(all(flags.values()))}


def diagnostics(rows):
    losses = []
    roles = []
    confusion = []
    for m in ARMS:
        seq = [r["results"][m] for r in rows if r["supported"]]
        if len(seq) != 24:
            raise ValueError("Changed diagnostic subset")
        counts = [sum(r[k] for r in seq) for k in STEPS]
        if any(
            any(
                a < b
                for a, b in zip(
                    [1] + [v[k] for k in STEPS[:-1]], [v[k] for k in STEPS], strict=True
                )
            )
            for v in seq
        ):
            raise ValueError("Non nested")
        losses.append(
            {
                "arm": m,
                "n": len(seq),
                **{
                    "miss_" + k: a - b
                    for k, a, b in zip(
                        STEPS, [len(seq)] + counts[:-1], counts, strict=True
                    )
                },
                "full": counts[-1],
            }
        )
        if m not in ("top64", "greedy64"):
            continue
        for group in ("structure", "role", "supported"):
            sub = [
                r["forced"][m]
                for r in rows
                if m in r["forced"]
                and (
                    group == "structure"
                    or (group == "role" and r["forced"][m]["role"])
                    or (group == "supported" and r["supported"])
                )
            ]
            levels = [r["proof"]["score"] for r in sub]
            header = {"arm": m, "group": group}
            roles.append(
                {
                    **header,
                    "n": len(sub),
                    "available": sum(r["role"] for r in sub),
                    "median": sum(r["median"] for r in sub),
                    **{
                        k: sum(s >= j for s in levels)
                        for j, k in enumerate(("kind", "direction", "full"), 2)
                    },
                }
            )
            for key in ("seam_equal", "ease", "gather"):
                seams = [(p, z) for r in sub for q, p, z in r["seams"] if q == key]
                confusion.append(
                    {
                        **header,
                        "truth": key,
                        "n": len(seams),
                        **{
                            k: sum(p == k for p, z in seams)
                            for k in ("seam_equal", "ease", "gather")
                        },
                        "side_error": sum(z == 2 for p, z in seams),
                        "amount_error": sum(z == 3 for p, z in seams),
                        "correct": sum(z == 4 for p, z in seams),
                    }
                )
    return {
        "wide_source_losses.csv": losses,
        "wide_source_forced.csv": roles,
        "wide_source_confusion.csv": confusion,
    }


def tables(rows):
    totals = {}
    copies = []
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
            if m == "greedy64":
                continue
            delta = [
                [v["results"]["greedy64"][k] - v["results"][m][k] for k in old.METRICS]
                for v in seq
            ]
            for k, values, z in zip(
                old.METRICS,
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
        "wide_source_scores.csv": list(totals.values()),
        "wide_source_copies.csv": copies,
        "wide_source_pairs.csv": pairs,
        "wide_source_gate.csv": [decision(totals)],
        **diagnostics(rows),
    }


def run(data, root, paired, refs, archive, full, published):
    src = read(root / wide.STUDY / "protocol.json")
    prev = read(root / old.STUDY / "protocol.json")
    if (
        src["paired"] != prev["paired"]
        or prev["paired"] != digest(paired / "paired.json")
        or prev["refs"] != digest(refs)
        or src["code"] != digest(Path(wide.__file__))
        or src["spec"] != digest(wide.SPEC)
        or prev["code"] != digest(Path(old.__file__))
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
    ctx = pred.Context(lib, read(path))
    tag = {
        "archives": {wide.STUDY: archive, old.STUDY: SHORT, wide.depth.STUDY: DEPTH},
        "spec": src["spec"],
        "paired": src["paired"],
        "refs": prev["refs"],
        "code": digest(Path(__file__)),
        "modules": [digest(Path(m.__file__)) for m in (model, pred, grade, old, wide)],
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
    pop = pred.store.old.cohort(paired, refs)

    def process(i, items, sig):
        return evaluate(ctx, lib, items, sig, pop[i - 1])

    if full:
        pred.store.old.base.check(root / STUDY, "first")
    else:
        idx = {k: pred.store.old.bind(root / k, v) for k, v in tag["archives"].items()}
        count = 0
        for i in range(1, 501):
            items = [pred.store.old.checked(root / k, v, i) for k, v in idx.items()]
            if items[1]["novel"]:
                process(i, items, {k: v[f"case_{i:03d}.json"] for k, v in idx.items()})
                count += 1
                if count == 4:
                    break
    pred.store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
