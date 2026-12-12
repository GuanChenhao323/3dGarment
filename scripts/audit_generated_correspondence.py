"""Measure panel-order sensitivity without selecting correspondences using seam labels."""

import argparse
import csv
import itertools
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from predict_stitch_program import digest, record_json
from scipy.optimize import linear_sum_assignment
from score_stitch_program import checked, reference

from sewable.eval.metrics import UNMATCHED_COST, _geoms, chamfer_2d, match_edges
from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.schema import text_to_pattern

EPS_MM = 1e-8
PILOT = (*range(1, 13), 53, 291)
ARCHIVE = "8b18a22c06de13159df0f2213020e52461004de4c3e7328a171891d6e1804d5d"


def assignment(cost):
    i, j = linear_sum_assignment(cost)
    return dict(zip(i.tolist(), j.tolist(), strict=True)), float(cost[i, j].sum())


def options(cost):
    """Certify feasibility of forced assignments for one or two panels. None means unmatched."""
    n, m = cost.shape
    square = np.zeros((max(n, m), max(n, m)))
    square[:n, :m] = cost
    limit = assignment(cost)[1] + EPS_MM

    @cache
    def allowed(forced):
        rows = [i for i, j in forced]
        real = [j for i, j in forced if j is not None]
        dummy = len(rows) - len(real)
        if (
            len(rows) != len(set(rows))
            or len(real) != len(set(real))
            or dummy > max(0, n - m)
        ):
            return False
        cols = real + list(range(m, m + dummy))
        fixed = sum(cost[i, j] for i, j in forced if j is not None)
        left = np.delete(np.delete(square, rows, axis=0), cols, axis=1)
        return fixed + assignment(left)[1] <= limit

    candidates = [*range(m)] + ([None] if n > m else [])
    single = [[j for j in candidates if allowed(((i, j),))] for i in range(n)]

    def possible(i, k):
        if i == k:
            return [(j, j) for j in single[i]]
        return [
            (j, l)
            for j, l in itertools.product(single[i], single[k])
            if allowed(((i, j), (k, l)))
        ]

    return single, possible


def translation(panel):
    p = (panel.placement or {}).get("translation")
    return np.asarray(p, dtype=float) if p is not None else None


def maps(pred, gt):
    p, g = (_geoms(x, 2.0, "centroid") for x in (pred, gt))
    cost = np.array([[chamfer_2d(a.samples, b.samples) for b in g] for a in p])
    cost = np.where(np.isfinite(cost), cost, UNMATCHED_COST)
    base, minimum = assignment(cost)
    rev, _ = assignment(cost[:, ::-1])
    reverse = {i: len(g) - 1 - j for i, j in rev.items()}
    # Secondary, deterministic control uses only placement and name order for remaining ties.
    # Never choose by stitch overlap or by the accuracy of transferred relations.
    pi = sorted(range(len(p)), key=lambda i: p[i].name)
    gi = sorted(range(len(g)), key=lambda j: g[j].name)

    def secondary(i, j):
        a, b = translation(pred.panels[p[i].name]), translation(gt.panels[g[j].name])
        if a is None or b is None:
            return 1.0
        return min(1.0, float(np.linalg.norm(a - b)) / 5000)

    bias = np.array([[secondary(i, j) for j in gi] for i in pi])
    ordered = cost[np.ix_(pi, gi)]
    tied, _ = assignment(ordered + bias * (EPS_MM / max(1, len(p))))
    placement = {pi[i]: gi[j] for i, j in tied.items()}
    variants = {"base": base, "reverse": reverse, "placement": placement}
    for chosen in variants.values():
        if abs(sum(cost[i, j] for i, j in chosen.items()) - minimum) > EPS_MM:
            raise ValueError("Control increased optimal contour cost")
    return [a.name for a in p], [b.name for b in g], cost, variants


def inspect(pred, gt, truth):
    pn, gn, cost, variants = maps(pred, gt)
    idx = {name: i for i, name in enumerate(pn)}
    single, possible = options(cost)
    stitches = {pair(s.a, s.b) for s in gt.stitches}

    @cache
    def edges(i, j):
        return match_edges(pred.panels[pn[i]], gt.panels[gn[j]])

    def edge(ref, j):
        if j is None:
            return None
        k = edges(idx[ref[0]], j).get(ref[1])
        return None if k is None else (gn[j], k)

    def signature(s, j, l):
        a, b = edge(s.a, j), edge(s.b, l)
        if a is None or b is None:
            return ("no_edge",)
        if pair(a, b) not in stitches:
            return ("no_pair",)
        c = truth.seam_relation_for_stitch(a, b)
        if c is None:
            return ("no_rule",)
        if c.type == "seam_equal":
            return (c.type,)
        return (
            c.type,
            int(tuple(c.args["a"]) != a),
            c.args["r" if c.type == "gather" else "r_max"],
        )

    counts = Counter()
    detail = []
    for s in pred.stitches:
        i, k = idx[s.a[0]], idx[s.b[0]]
        choices = possible(i, k)
        sigs = {signature(s, j, l) for j, l in choices}
        observed = {
            mode: signature(s, chosen.get(i), chosen.get(k))
            for mode, chosen in variants.items()
        }
        if not set(observed.values()) <= sigs:
            raise ValueError("Missing a feasible correspondence")
        is_match = lambda x: not x[0].startswith("no_")
        flags = {is_match(v) for v in sigs}
        if len(flags) > 1:
            group = "ambiguous"
        elif True in flags:
            group = "always"
        else:
            group = "never"
        counts[group] += 1
        counts["multiple_rules"] += len({v for v in sigs if is_match(v)}) > 1
        counts["base_unmatched_ambiguous"] += group == "ambiguous" and not is_match(
            observed["base"]
        )
        counts["base_missing_edge"] += observed["base"][0] == "no_edge"
        counts["base_wrong_pair"] += observed["base"][0] == "no_pair"
        counts["base_missing_rule"] += observed["base"][0] == "no_rule"
        for mode, v in observed.items():
            counts[mode + "_matches"] += is_match(v)
            counts[mode + "_switch"] += v != observed["base"]
        detail.append(
            {
                "stitch": [s.a, s.b],
                "group": group,
                "choices": sorted(sigs),
                "observed": observed,
            }
        )
    checks = {}
    for mode, chosen in variants.items():
        ident = tuple(sorted(chosen.items()))
        if ident not in checks:
            matching = {"pairs": [(pn[i], gn[j], float(cost[i, j])) for i, j in ident]}
            graph, info = intent_transfer(pred, gt, truth, matching=matching)
            report, valid, seen = checked(pred, graph)
            checks[ident] = (
                info["n_gt_match"],
                int(
                    bool(info["n_gt_match"])
                    and len(seen) == len(pred.stitches)
                    and t2_from_report(report)
                ),
                len(seen - valid),
            )
        matches, t2, bad = checks[ident]
        if matches != counts[mode + "_matches"]:
            raise ValueError("Inconsistent independent transfer")
        counts[mode + "_t2"] = t2
        counts[mode + "_fails"] = bad
    data = {
        "panels": len(pn),
        "ambiguous_panels": sum(len(x) > 1 for x in single),
        "n_pred": len(pred.stitches),
        "n_gt": len(gt.stitches),
        **{
            k: counts[k]
            for k in (
                "always",
                "ambiguous",
                "never",
                "multiple_rules",
                "base_unmatched_ambiguous",
                "base_missing_edge",
                "base_wrong_pair",
                "base_missing_rule",
            )
        },
        **{
            mode + "_" + k: counts[mode + "_" + k]
            for mode in variants
            for k in ("matches", "switch", "t2", "fails")
        },
    }
    if data["always"] + data["ambiguous"] + data["never"] != len(pred.stitches):
        raise ValueError("Incomplete seam classification")
    return data, detail


def summarize(rows):
    valid = [r for r in rows if r["status"] == "ok"]
    result = {
        "n": len(rows),
        "status": dict(Counter(r["status"] for r in rows)),
        **{
            k: sum(r[k] for r in valid) for k in valid[0] if k not in ("rank", "status")
        },
    }
    result["ambiguous_designs"] = sum(r["ambiguous"] > 0 for r in valid)
    for mode in ("reverse", "placement"):
        for k in ("t2", "matches", "fails"):
            diffs = [x[mode + "_" + k] - x["base_" + k] for x in valid]
            result[mode + "_" + k + "_changed"] = sum(x != 0 for x in diffs)
        result[mode + "_switched_designs"] = sum(x[mode + "_switch"] > 0 for x in valid)
    return result


def run(root, out, full):
    import json

    ranks = list(range(1, 454)) if full else PILOT
    source = root / "pilot4b/geomonly/raw.jsonl"
    refs = root / "sft/freeze_v2_len/sft.test.jsonl"
    if digest(source) != ARCHIVE:
        raise ValueError("Unexpected image outputs")
    with source.open() as f:
        cases = {i: x for i, x in enumerate(map(json.loads, f), 1) if i in ranks}
    wanted = {x["garment_id"] for x in cases.values()}
    if len(wanted) != len(ranks):
        raise ValueError("Unpaired input archive")
    with refs.open() as f:
        truth = {
            x["garment_id"]: x for x in map(json.loads, f) if x["garment_id"] in wanted
        }
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "archive": ARCHIVE,
            "reference": digest(refs),
            "epsilon_mm": EPS_MM,
            "code": digest(Path(__file__)),
            "metrics": digest(Path("sewable/eval/metrics.py")),
            "ranks": ranks,
        },
    )
    rows = []
    for i, x in cases.items():
        ref = truth.get(x["garment_id"])
        pred = text_to_pattern(x["text"])[0]
        if pred.meta["rejected"] or ref is None:
            rows.append(
                {
                    "rank": i,
                    "status": (
                        "generation_rejected"
                        if pred.meta["rejected"]
                        else "missing_reference"
                    ),
                }
            )
            continue
        data, detail = inspect(pred, *reference(ref))
        record_json(
            out / f"case_{i:03d}.json",
            json.loads(json.dumps({"id": x["id"], "seams": detail})),
        )
        rows.append({"rank": i, "status": "ok", **data})
        if i % 20 == 0:
            print(i, flush=True)
    summary = summarize(rows)
    with (out / "scores.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    record_json(out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    run(a.root, a.out, a.all)
