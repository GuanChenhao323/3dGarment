"""Learn ordinary seam-line deviations from clean training designs and detect introduced errors."""

import argparse
import json
from array import array
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
from compare_visible_repairs import SEAMS, pair
from trace_sparse_repairs import by_id


def relations(text):
    out = defaultdict(list)
    for c in json.loads(text)["constraints"]:
        if c[0] in SEAMS:
            out[pair(*c[1:3])].append(c)
    return out


def lengths(record):
    out = {}
    for a, b, _, la, lb in json.loads(record["geometry_text"])["stitches"]:
        k = pair(a, b)
        out[k] = (la, lb) if tuple(a) == k[0] else (lb, la)
    return out


def residual(k, sides, c):
    if c[0] == "seam_equal":
        return (k, c[0], 0), sides[0] - sides[1]
    direction = int(tuple(c[1]) == k[1])
    a, b = sides[direction], sides[1 - direction]
    if c[0] == "gather":
        val = a / float(c[3]) - b
    else:
        val = min(a - b, 0) + max(a - (1 + float(c[3])) * b, 0)
    return (k, c[0], direction), val


def fit(args, held_out):
    samples = defaultdict(lambda: array("d"))
    designs = set()
    with args.train.open() as f:
        for r in map(json.loads, islice(f, args.train_limit)):
            if (
                r["split"] != "train"
                or r["design_id"] in held_out
                or r["meta"].get("perturb_geometry")
            ):
                raise ValueError("Invalid clean training row")
            if "__default_body__" not in r["id"] or r["design_id"] in designs:
                continue
            designs.add(r["design_id"])
            cs = relations(r["messages"][-1]["content"][0]["text"])
            for k, sides in lengths(r).items():
                (c,) = cs[k]
                key, val = residual(k, sides, c)
                samples[key].append(val)
    bands = {
        k: [len(v), *np.quantile(v, [0.10, 0.50, 0.90]).tolist()]
        for k, v in samples.items()
    }
    return len(designs), bands


def detection(truth, scores):
    y, s = np.asarray(truth, dtype=int), np.asarray(scores, dtype=float)
    order = np.argsort(-s, kind="stable")
    end = np.r_[s[order][:-1] != s[order][1:], True]
    tp = np.cumsum(y[order])[end]
    precision = tp / np.arange(1, len(y) + 1)[end]
    return {
        "positive": int(y.sum()),
        "n": len(y),
        "average_precision": float(np.dot(np.diff(np.r_[0, tp]), precision) / y.sum())
        if y.sum()
        else None,
        "at_1mm": {
            "true_positive": int(y[s > 1].sum()),
            "all_flagged": int((s > 1).sum()),
        },
    }


def training_bands(path, mode, include_zero=True):
    data = json.loads(path.read_text())
    if set(data) != {"training_designs", "calibration"}:
        raise ValueError("Expected the training-only calibration table")
    table, pooled = {}, defaultdict(list)
    for k, typ, orientation, n, lo, _, hi in data["calibration"]:
        if n < 20:
            continue
        key = (pair(*k), typ, orientation)
        lower, upper = (max(-lo, 0), max(hi, 0)) if include_zero else (-lo, hi)
        table[key] = (lower, upper)
        pooled[typ].append((n, lower, upper))
    if mode == "pooled":
        widths = {
            t: np.average(np.asarray(v)[:, 1:], axis=0, weights=np.asarray(v)[:, 0])
            for t, v in pooled.items()
        }
        table = {key: widths[key[1]] for key in table}
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "clean", "records", "predictions", "out"):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument("--train-limit", type=int)
    ap.add_argument(
        "--save-calibration",
        type=Path,
        help="Save the training-only bands separately for repair",
    )
    args = ap.parse_args()
    clean, records = by_id(args.clean, 500), by_id(args.records, 500)
    preds = by_id(args.predictions)
    if len(clean) != 500 or list(clean) != list(records) or set(clean) != set(preds):
        raise ValueError("Different validation cohorts")
    n, bands = fit(args, {r["design_id"] for r in records.values()})
    if args.save_calibration:
        with args.save_calibration.open("x") as f:
            json.dump(
                {
                    "training_designs": n,
                    "calibration": [[*k, *v] for k, v in bands.items()],
                },
                f,
            )
    method_names = ("nominal", "median", "interval")
    rows = []
    for gid, r in records.items():
        if r["messages"][-1] != clean[gid]["messages"][-1]:
            raise ValueError("Reference graph changed")
        cs = relations(r["messages"][-1]["content"][0]["text"])
        original = lengths(clean[gid])
        try:
            prediction = relations(preds[gid]["text"])
        except (KeyError, IndexError, ValueError, TypeError):
            prediction = {}
        for k, sides in lengths(r).items():
            (c,) = cs[k]
            _, noisy = residual(k, sides, c)
            _, native = residual(k, original[k], c)
            scores = dict.fromkeys(method_names, 0.0)
            observed = prediction.get(k, [])
            count = 0
            decoded = False
            if len(observed) == 1:
                try:
                    key, value = residual(k, sides, observed[0])
                    if not np.isfinite(value):
                        raise ValueError("Non-finite predicted residual")
                    count, lo, med, hi = bands.get(key, (0, 0, 0, 0))
                    if count < 20:
                        lo = med = hi = 0
                    scores = {
                        "nominal": abs(value),
                        "median": abs(value - med),
                        "interval": max(lo - value, value - hi, 0),
                    }
                    decoded = True
                except (IndexError, TypeError, ValueError, ZeroDivisionError):
                    pass
            rows.append(
                {
                    "id": gid,
                    "pair": k,
                    "type": c[0],
                    "clean_abs_mm": abs(native),
                    "input_abs_mm": abs(noisy),
                    "introduced_error": abs(noisy) - abs(native) >= 1 - 1e-8,
                    "decoded": decoded,
                    "training_count": count,
                    "scores": scores,
                }
            )
    summary = {}
    for group in ("all", "seam_equal", "ease", "gather"):
        selected = [r for r in rows if group == "all" or r["type"] == group]
        summary[group] = {
            k: detection(
                [r["introduced_error"] for r in selected],
                [r["scores"][k] for r in selected],
            )
            for k in method_names
        }
    with args.out.open("x") as f:
        json.dump(
            {
                "training_designs": n,
                "calibration": [[*key, *value] for key, value in bands.items()],
                "summary": summary,
                "rows": rows,
            },
            f,
        )


if __name__ == "__main__":
    main()
