"""Verify tied bundles independently on the same autonomously generated plans."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_interval_neighbors import FIELDS, STAGES, grade
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from predict_tied_bundles import ALL, ARMS, POLICIES, SOURCES, SPEC, plans
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

SEALED = "f99393556b3e1ad014ac9840b424ea9a10df60821bf193ba6f8479d034d5a9d6"


def group_counts(groups):
    out = {
        "linked": int(bool(groups)),
        "groups": len(groups),
        "members": 0,
        "illegal": 0,
        "disagree": 0,
        "variables": 0,
        "saved": 0,
        "role_changed": 0,
        "amount_changed": 0,
    }
    for block in groups:
        choices = block["choices"]
        size = len(block["members"])
        out["members"] += size
        for k in ("independent", "state", "amount", "tied", "shift", "uniform"):
            labels = [j for j, _ in choices[k]]
            ratios = [r for _, r in choices[k]]
            allowed = labels in block["states"]
            common = max(ratios) - min(ratios) <= 1e-6
            if k in ("tied", "shift", "uniform") and not (common and allowed):
                raise ValueError("Tied state mismatch")
            if k == "state" and not allowed:
                raise ValueError("State mismatch")
            if k == "amount" and (
                allowed
                and not common
                or labels != [j for j, _ in choices["independent"]]
            ):
                raise ValueError("Amount changed roles or failed to share")
            if k == "independent":
                out["illegal"] += int(not allowed)
                out["disagree"] += int(allowed and not common)
            if k == "tied":
                variable = block["variable"][block["states"].index(labels)]
                if len(set(variable)) != 1:
                    raise ValueError("Mixed variability")
                out["variables"] += variable[0]
                out["saved"] += variable[0] * (size - 1)
        for (a, x), (b, y) in zip(choices["independent"], choices["tied"], strict=True):
            out["role_changed"] += int(a != b)
            out["amount_changed"] += int(a == b and abs(x - y) > 1e-6)
    return out


def evaluate(ref, v, pred, orig, old):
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
        counts = group_counts([pred["groups"][j] for j in r["groups"]])
        data = named(plan)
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
            if policy == "amount" and (
                z["side"] != base["side"] or min(3, z["level"]) != min(3, base["level"])
            ):
                raise ValueError("Wrong role change")
            if not counts["linked"] and ops != r["codes"]["independent"]:
                raise ValueError("Unlinked intervention")
            scores[policy] = {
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
                if ctrl == "tied":
                    continue
                metrics = ("full", "full_rule", "three")

                def compare(r, keys=keys, ctrl=ctrl, metrics=metrics):
                    result = []
                    for k in keys:
                        z = r["results"][k]["scores"]
                        v = z[ctrl] if ctrl != "original" else r["original"][k]
                        result.append([z["tied"][f] - v[f] for f in metrics])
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
    result = {"tiebundle_scores.csv": scores, "tiebundle_links.csv": decisions}
    if not first:
        result["tiebundle_effects.csv"] = effects
    return result


def run(root, paired, refs, first, published):
    private(root)
    sources = {
        **SOURCES,
        "tied_predictions": "predict_tied_bundles",
        "interval_grade": "grade_interval_neighbors",
    }
    src = {k: inputs(root / k, "all", v) for k, v in sources.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in sources}
    p = src["tied_predictions"][0]
    b = src["interval_grade"][0]
    if (
        hashes["tied_predictions"] != SEALED
        or p["spec"] != digest(SPEC)
        or any(not hashes[k] == p["origin"][k] == b["inputs"][k] for k in SOURCES)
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
                "cluster_plan_rules",
                "summarize_visual_mates",
                "marginal_draw",
            )
        ),
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        ids = {k: f[name] for k, (_, f) in src.items()}
        a, c, orig, pred, old = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if any(not pred["input"][k] == ids[k] == old["input"][k] for k in SOURCES):
            raise ValueError("Changed case")
        v = plans(a, c)
        original = {
            k: dict(
                full=int(old["results"][k]["original"]["level"] == 4),
                **{f: old["results"][k]["original"][f] for f in ("full_rule", "three")},
            )
            for k in v
        }
        rows.append(
            dict(
                rank=i,
                input=ids,
                original=original,
                results=evaluate(truth[i - 1], v, pred, orig, old),
                **{k: old[k] for k in ("group", "unseen", "novel")},
            )
        )
    out = root / "tied_grade"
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
