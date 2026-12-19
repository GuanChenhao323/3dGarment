"""Verify co-occurrence programs independently on the same autonomously generated plans."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, quality, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_interval_neighbors import FIELDS, STAGES, grade
from grade_typed_links import SUPPORT
from joint_occurrences import POLICIES
from marginal_draw import seal
from operation_distance import mark
from plan_conditional_links import PILOT, private
from predict_bundle_axis import addresses
from predict_joint_occurrences import INPUTS, SPEC
from predict_stitch_program import digest, read
from predict_tied_bundles import ALL, ARMS, plans
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

SEALED = "3809b55724da30250bec49a1f010be7412d87c87344a2b17fb747a685ad129c5"


def group_counts(groups, slots, stitches, codes, truth):
    targets = {}
    for i, (a, b, _) in enumerate(stitches):
        if pair(a, b) in truth:
            k, d, v, leng = truth[pair(a, b)]
            targets[i] = (k, d == a, v, leng)
    hits = {
        p: {i for i, q in targets.items() if quality(mark(codes[p][i]), q) == 4}
        for p in POLICIES
    }
    members = []
    counts = {
        "groups": len(groups),
        "complete": 0,
        "common": 0,
        "fallback": 0,
        "fixed_fallback": 0,
        "sum_fallback": 0,
    }
    for g in groups:
        for k in ("common", "fallback", "fixed_fallback", "sum_fallback"):
            counts[k] += int(bool(g[k]))
        idx = {i for i, (h, _, _) in enumerate(slots) if h in g["members"]}
        if not idx or any(idx & z for z in members):
            raise ValueError("Invalid grouping")
        members.append(idx)
        counts["complete"] += int(idx <= targets.keys())
    extra = {}
    for p, hit in hits.items():
        if any(
            codes[p][i] != codes["tied"][i]
            for i in set(range(len(slots))).difference(*members)
        ):
            raise ValueError("Changed outside groups")
        changed = 0
        for g in groups:
            labels, ratios = zip(*g["choices"][p], strict=True)
            old = g["choices"]["tied"]
            if p != "independent" and (
                list(labels) not in g["states"] or max(ratios) - min(ratios) > 1e-6
            ):
                raise ValueError("Infeasible choices")
            if p == "fixed" and list(labels) != [j for j, _ in old]:
                raise ValueError("Fixed label changed")
            changed += int(
                any(
                    j != l or abs(x - y) > 1e-6
                    for (j, x), (l, y) in zip(g["choices"][p], old, strict=True)
                )
            )
        extra[p] = {
            "gain": len(hit - hits["tied"]),
            "loss": len(hits["tied"] - hit),
            "whole": sum(z <= hit for z in members),
            "changed": changed,
        }
    return counts, extra, hits


def evaluate(ref, v, pred, orig, old, m):
    truth = expected(*reference(ref))
    target = rings(
        annotated(structure(json.loads(ref["geometry_text"])), truth=truth), True
    )
    out = {}
    for k, plan in v.items():
        base = old["results"][k]["joint"]
        r = pred["runs"][k]
        if orig["runs"][k]["joint"] != r["codes"]["independent"]:
            raise ValueError("Changed independent command")
        data = named(plan)
        slots = addresses({**plan, "operations": orig["runs"][k]["original"]}, m)
        counts, extra, hits = group_counts(
            [pred["groups"][j] for j in r["groups"]], slots, data[1], r["codes"], truth
        )
        cache = {}
        scores = {}
        for policy in POLICIES:
            ops = r["codes"][policy]
            key = compact(ops)
            if key not in cache:
                cache[key] = grade(data, ops, truth, target, base["level"] > 0)
            z = cache[key]
            if policy == "independent" and z != base:
                raise ValueError("Previous grade drift")
            if z["three"] != len(hits[policy]):
                raise ValueError("Different hits")
            scores[policy] = {
                **extra[policy],
                **{s: int(z["level"] >= i) for i, s in enumerate(STAGES, 1)},
                **{f: z[f] for f in FIELDS},
            }
        out[k] = {"scores": scores, "counts": counts}
    return out


def tables(rows, first):
    scores = []
    effects = []
    decisions = []
    for tag, n in SUPPORT.items():
        g = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(g) != n:
            raise ValueError("Wrong denominators")
        if not g:
            continue
        for arm in ARMS:
            keys = [arm + "_" + s for s in ALL]
            for k in keys:
                ctx = {"support": tag, "plan": k, "n": len(g)}
                values = [r["results"][k] for r in g]
                decisions.append(
                    dict(
                        **ctx,
                        **{
                            f: sum(v["counts"][f] for v in values)
                            for f in values[0]["counts"]
                        },
                    )
                )
                for policy in POLICIES:
                    agg = {
                        f: sum(v["scores"][policy][f] for v in values)
                        for f in values[0]["scores"][policy]
                    }
                    scores.append(dict(**ctx, reader=policy, **agg))
            if first:
                continue
            for ctrl in (*POLICIES, "original"):
                if ctrl == "joint":
                    continue
                metrics = ("full", "full_rule", "three")

                def compare(r, keys=keys, ctrl=ctrl, metrics=metrics):
                    result = []
                    for k in keys:
                        z = r["results"][k]["scores"]
                        v = z[ctrl] if ctrl != "original" else r["original"][k]
                        result.append([z["joint"][f] - v[f] for f in metrics])
                    return result

                raw = np.array([compare(r) for r in g])
                delta = raw.mean(1)
                grouped = cluster([r["group"] for r in g], delta)
                for f, d, (m, lo, hi), z in zip(
                    metrics,
                    raw.transpose(2, 0, 1),
                    interval(delta),
                    grouped,
                    strict=True,
                ):
                    effects.append(
                        {
                            "support": tag,
                            "arm": arm,
                            "control": ctrl,
                            "metric": f,
                            "n": len(g),
                            "gain": int(d[d > 0].sum()),
                            "loss": int(-d[d < 0].sum()),
                            "net": int(d.sum()),
                            "delta_ppm": m,
                            "lo_ppm": lo,
                            "hi_ppm": hi,
                            "groups": z["groups"],
                            "group_lo": z["lo_ppm"],
                            "group_hi": z["hi_ppm"],
                        }
                    )
    result = {"jointocc_scores.csv": scores, "jointocc_links.csv": decisions}
    if not first:
        result["jointocc_effects.csv"] = effects
    return result


def run(root, paired, refs, first, published):
    private(root)
    sources = {
        **INPUTS,
        "occurrence_predictions": "predict_joint_occurrences",
        "tied_grade": "grade_tied_bundles",
        "interval_grade": "grade_interval_neighbors",
    }
    src = {k: inputs(root / k, "all", v) for k, v in sources.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in sources}
    p = src["occurrence_predictions"][0]
    b = src["tied_grade"][0]
    if (
        hashes["occurrence_predictions"] != SEALED
        or p["spec"] != digest(SPEC)
        or any(not hashes[k] == p["origin"][k] == b["inputs"][k] for k in INPUTS)
        or not digest(paired / "paired.json") == p["paired"] == b["paired"]
        or digest(refs) != b["refs"]
    ):
        raise ValueError("Changed archives")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "inputs": hashes,
        "refs": b["refs"],
        "paired": b["paired"],
        "helpers": signature(
            (
                *sources.values(),
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "stitch_topology",
                "score_rule_recovery",
                "score_stitch_program",
                "score_coupled_images",
                "operation_distance",
                "predict_bundle_axis",
                "joint_occurrences",
                "cluster_plan_rules",
                "summarize_visual_mates",
                "marginal_draw",
            )
        ),
    }
    fit = root / "typed_fit/all/done.json"
    if (
        digest(fit) != src["typed_draw"][0]["fit"]
        or hashes["tied_grade"]
        != "8179600093ff053f5c6eafd68cd010b4cf2e07ade11281a7475810008e9769a8"
    ):
        raise ValueError("Changed comparison")
    m = read(fit)
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        ids = {k: f[name] for k, (_, f) in src.items()}
        a, c, orig, baseline, pred, prior, old = [
            checked(root / k, f, i) for k, (_, f) in src.items()
        ]
        if any(not pred["input"][k] == ids[k] == prior["input"][k] for k in INPUTS):
            raise ValueError("Changed case")
        v = plans(a, c)
        original = {
            k: dict(
                full=int(old["results"][k]["original"]["level"] == 4),
                **{f: old["results"][k]["original"][f] for f in ("full_rule", "three")},
            )
            for k in v
        }
        z = evaluate(truth[i - 1], v, pred, orig, old, m)
        for k in v:
            if pred["runs"][k]["groups"] != baseline["runs"][k]["groups"]:
                raise ValueError("Changed members")
            for policy in ("tied", "independent"):
                if pred["runs"][k]["codes"][policy] != baseline["runs"][k]["codes"][
                    policy
                ] or any(
                    z[k]["scores"][policy][f] != value
                    for f, value in prior["results"][k]["scores"][policy].items()
                ):
                    raise ValueError("Changed baseline")
        rows.append(
            dict(
                rank=i,
                input=ids,
                original=original,
                results=z,
                **{k: old[k] for k in ("group", "unseen", "novel")},
            )
        )
    out = root / "occurrence_grade"
    data = tables(rows, first)
    if not published:
        seal(out, meta, rows, first, data)
    part = "first" if first else "all"
    m, files = inputs(out, part, Path(__file__).stem)
    if meta != m or any(
        checked(out, files, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different evaluation")
    for k, t in data.items():
        path = out / part / k
        if (
            path.read_bytes() != render(t)
            or published
            and path.read_bytes() != Path("reports", k).read_bytes()
        ):
            raise ValueError("Changed aggregate")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
