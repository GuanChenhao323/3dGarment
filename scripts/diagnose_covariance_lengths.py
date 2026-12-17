"""Post hoc diagnostic on unchanged reference addresses in the sealed development screen."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_contour_covariance import addresses, reason
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from contour_covariance import compact, parse_output, system
from contour_covariance import residual as surrogate
from draw_port_stream import checked
from grade_contour_covariance import LOCK
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from repair_rectangular_panels import residual

from sewable.gen.stitch_program import expand

GRADE = "a92edde6b538687cc25089c5b81f9a3c3c93daaa1c462ac57e28f566aff920c4"


def identity(op):
    if op[0] == "seam_equal":
        return (op[0], pair(*op[1:3]))
    return (op[0], tuple(op[1]), tuple(op[2]), op[3])


def analyze(row, blind):
    t = row["traces"]
    a, b = t["no_ease"], t["full"]
    obj = blind["drawings"]["full"]["geometry"]
    stitches = obj["stitches"]
    left, right = (addresses(stitches, s) for s in (a, b))
    p = None
    ops = expand(obj, blind["rules"])
    targets = [{pair(*op[1:3]): op for op in s["ops"]} for s in (a, b)]
    length_loss = (
        row["scores"]["no_ease"]["clean"] and reason(row["scores"]["full"]) == "length"
    )
    result = defaultdict(Counter)
    summary = Counter()
    for j, (x, y, op) in enumerate(zip(left, right, ops, strict=True)):
        if x is None or y is None or x[0] != y[0]:
            continue
        key = pair(*op[1:3])
        ref = targets[1][key]
        if identity(ref) != identity(targets[0][key]):
            raise ValueError("Different reference on a stable address")
        fit = op if op[0] == "gather" else ["seam_equal", *op[1:3]]
        label = (
            ref[0],
            op[0],
            "same" if identity(fit) == identity(ref) else "different",
        )
        stats = result[label]
        stats["stable"] += 1
        if x[1] and not y[1]:
            stats["corrected"] += 1
        if x[1] or not y[1]:
            continue
        if p is None:
            p = parse_output(compact(obj), "geometry")[0]
            sys = system(obj, blind["rules"])
            v = np.concatenate([np.asarray(s["verts"], float) for s in obj["panels"]])
            approx = abs(surrogate(v.ravel(), sys))
        mm = residual(p, ref)
        if mm <= 3:
            raise ValueError("Violation not reproduced")
        stats["introduced"] += 1
        stats["to4" if mm <= 4 else "to6" if mm <= 6 else "above6"] += 1
        stats["fit_failed"] += int(residual(p, fit) > 3)
        if label[2] == "same" and ref[0] == "seam_equal":
            delta = approx[j] * np.sqrt(2)
            stats["approx_over"] += int(delta > 3)
            stats["normalized_over"] += int(approx[j] > 3)
            stats["straight"] += int(not sys[2][2 * j : 2 * j + 2].any())
            stats["discrepancy_over_100um"] += int(abs(delta - mm) > 0.1)
            stats["four_steps"] += int(len(blind["costs"]["full"]) == 5)
        if length_loss:
            stats["in_loss"] += 1
            stats["affected_losses"] = 1
            summary["stable_harm"] = 1
            if label[2] == "same":
                summary["identical_objective"] = 1
    if length_loss:
        summary["length_loss"] = 1
    return result, summary


def run(root, first, published):
    private(root)
    src = root / "covariance_grade"
    raw = root / "contour_covariance"
    m, f = inputs(src, "all", "grade_contour_covariance")
    _, g = inputs(raw, "all", "contour_covariance")
    if not (
        digest(src / "all/done.json") == GRADE
        and digest(raw / "all/done.json")
        == m["sources"]["contour_covariance"]
        == LOCK["contour_covariance"]
    ):
        raise ValueError("Unexpected receipts")
    counts = defaultdict(Counter)
    total = Counter()
    for i in PILOT if first else range(1, 501):
        row = checked(src, f, i)
        if row["input"]["contour_covariance"] != g[f"case_{i:03d}.json"]:
            raise ValueError("Changed drawing")
        result, summary = analyze(row, checked(raw, g, i))
        total.update(summary)
        for key, t in result.items():
            counts[key].update(t)
    fields = (
        "stable",
        "corrected",
        "introduced",
        "to4",
        "to6",
        "above6",
        "fit_failed",
        "in_loss",
        "affected_losses",
        "approx_over",
        "normalized_over",
        "straight",
        "discrepancy_over_100um",
        "four_steps",
    )
    data = [
        {"reference": a, "typed": b, "construction": c, **{k: t[k] for k in fields}}
        for (a, b, c), t in sorted(counts.items())
    ]
    print(dict(total))
    if first:
        return
    if [sum(t[k] for t in counts.values()) for k in fields[:3]] != [
        9145,
        49,
        264,
    ] or total["length_loss"] != 14:
        raise ValueError("Unreconciled screen")
    blob = render(data)
    if published:
        if blob != Path("reports/covariance_lengths.csv").read_bytes():
            raise ValueError("Changed diagnostic")
    else:
        print(blob.decode("ascii"), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
