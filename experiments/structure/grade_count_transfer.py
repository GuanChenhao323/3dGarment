"""Score the transferred count policies only after all projections are archived."""

import argparse
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import execute_command_counts as pred
from experiments.structure import grade_height_programs as base
from sewable.gen.stitch_program import compact, expand

store = pred.store
audit = base.audit
STUDY = "grade_count_transfer"
CONTROL = "e0c8d4dbcc17e9202f98049318f3b197a9edeedefa334137fd42cc6af8472073"
CONTROLS = ("predicted", "type", "mode", "equal", "raw")
ARMS = ("aligned", *CONTROLS)


def grade(items, sig, ref):
    new, source, raw, hist, top = items
    if (
        any(
            new["input"][k] != sig[k] or hist["input"][k] != sig[k] for k in pred.INPUTS
        )
        or hist["input"]["height_grade"] != sig["height_grade"]
        or hist["group"] != top["group"]
    ):
        raise ValueError("Mismatched controls")
    _, entry = pred.source([source, raw], sig)
    scores = hist["scores"]["height"].copy()
    result = {k: hist[k] for k in ("group", "unseen", "novel")}
    result.update(
        scores=scores, fallback=new.get("fallback", 0), computed=new.get("computed", 0)
    )
    if entry is None or entry["drawing"]["status"] != "ok":
        if not new.get("rejection") or not scores["raw"]["generation_rejected"]:
            raise ValueError("Missing failure")
        scores.update(dict.fromkeys(pred.ARMS, scores["raw"]))
        return result
    d = entry["drawing"]
    obj = d["geometry"]
    structure = top["outputs"]["height"]
    exact = structure["exact"]
    known = {}
    proof = {}
    for k, a in (
        ("predicted", "height_predicted"),
        ("mode", "height_mode"),
        ("equal", "equal"),
    ):
        known[compact([entry["rules"][a], entry["solutions"][a]])] = k
    ready = False
    for arm in pred.ARMS:
        choices = new["rules"][arm]
        sol = new["solutions"][arm]
        key = compact([choices, sol])
        if key in known:
            owner = known[key]
            scores[arm] = scores[owner]
            proof[arm] = {"reused": owner}
            continue
        if not ready:
            truth = audit.reference(ref)
            initial, tr, p = audit.initial(d, *truth, None)
            if compact(tr) != compact(
                hist["proof"][raw["owners"]["height"]]["initial"]
            ):
                raise ValueError("Changed match")
            trace = audit.as_trace(tr)
            ctx = audit.mapping_of(p, ref, trace)
            issues = audit.failures(p)
            target = audit.expected(*truth)
            ready = True
        geo, q, proof[arm] = audit.geometry(p, ctx, trace, initial, issues, sol, exact)
        z = audit.program(
            q, geo, expand(obj, choices), target, obj["stitches"], trace, exact
        )
        z.update(base.decompose(z, structure))
        if (
            z["peak_um"] > 10000
            or z["joint"] != z["verified"] * z["full_rule"] * z["self_pass"]
        ):
            raise ValueError("Projection or score violation")
        scores[arm] = z
        known[key] = arm
    return {**result, "proof": proof}


def decision(t, pairs):
    a = t["all", "aligned"]
    z = t["all", "predicted"]
    (bound,) = [
        r["lo"]
        for r in pairs
        if r["group"] == "all"
        and r["control"] == "predicted"
        and r["metric"] == "joint"
    ]
    flags = {
        "paired": bound > 0,
        "controls": a["joint"] >= max(t["all", k]["joint"] for k in ("mode", "type")),
        "geometry": all(a[m] >= z[m] for m in ("t2", "verified", "valid")),
        "cuts": a["t1_fail"] <= z["t1_fail"],
        "fidelity": all(a[m] >= z[m] - 2000 * a["n"] for m in ("iou_sum", "f1_sum")),
    }
    return [
        {**{k: int(v) for k, v in flags.items()}, "advance": int(all(flags.values()))}
    ]


def tables(rows):
    totals = {}
    pairs = []
    extra = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Population")
        extra.append(
            {
                "group": g,
                "n": n,
                **{k: sum(r[k] for r in seq) for k in ("fallback", "computed")},
            }
        )
        for k in ARMS:
            v = [r["scores"][k] for r in seq]
            sums = {m: sum(z[m] for z in v) for m in v[0]}
            sums.update(
                iou_sum=sums["iou_ppm"],
                f1_sum=sums["f1_ppm"],
                peak_um=max(z["peak_um"] for z in v),
            )
            for m in ("iou_ppm", "f1_ppm", "cd_um"):
                sums[m] = round(sums[m] / n)
            if k == "raw":
                sums = {
                    m: v
                    for m, v in sums.items()
                    if m in (*audit.FIELDS, "peak_um", "iou_sum", "f1_sum")
                }
                sums = {
                    m: sums.get(m, 0)
                    for m in totals[g, "aligned"]
                    if m not in ("group", "arm", "n")
                }
            totals[g, k] = {"group": g, "arm": k, "n": n, **sums}
        for control in CONTROLS:
            keys = [
                m
                for m in base.METRICS
                if control != "raw" or m not in ("full_rule", "self_pass", "joint")
            ]
            delta = np.array(
                [
                    [r["scores"]["aligned"][m] - r["scores"][control][m] for m in keys]
                    for r in seq
                ],
                dtype=float,
            )
            for j, m in enumerate(keys):
                if m.endswith("_ppm"):
                    delta[:, j] /= 1e6
            stats = cluster([r["group"] for r in seq], delta)
            for m, d, q in zip(keys, delta.T, stats, strict=True):
                pairs.append(
                    {
                        "group": g,
                        "control": control,
                        "metric": m,
                        "higher": int(sum(d > 0)),
                        "lower": int(sum(d < 0)),
                        "groups": q["groups"],
                        "delta": q["delta_ppm"],
                        "lo": q["lo_ppm"],
                        "hi": q["hi_ppm"],
                    }
                )

    return {
        "count_transfer_scores.csv": list(totals.values()),
        "count_transfer_pairs.csv": pairs,
        "count_transfer_gate.csv": decision(totals, pairs),
        "count_transfer_cost.csv": extra,
    }


def run(root, paired, refs, archive, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    old = read(root / base.STUDY / "protocol.json")
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or cfg["paired"] != old["paired"]
        or old["refs"] != digest(refs)
        or cfg["spec"] != digest(pred.SPEC)
        or cfg["code"] != digest(Path(pred.__file__))
        or old["code"] != digest(Path(base.__file__))
    ):
        raise ValueError("Changed sources")
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "refs": old["refs"],
        "paired": cfg["paired"],
        "archives": {
            pred.STUDY: archive,
            **pred.INPUTS,
            base.STUDY: CONTROL,
            "height_grade": base.STRUCTURE,
        },
        "modules": [digest(Path(x.__file__)) for x in (pred, base, store)],
        "helpers": signature(
            (
                "grade_neutral_joint",
                "cluster_plan_rules",
                "score_stitch_vertex",
                "score_rule_recovery",
                "score_coupled_images",
                "run_free_boundary",
                "solve_local_seam_graph",
                "guard_cut_geometry",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = base.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: grade(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        parser.add_argument(k, type=Path)
    parser.add_argument("archive")
    for k in ("full", "published"):
        parser.add_argument("--" + k, action="store_true")
    run(**vars(parser.parse_args()))
