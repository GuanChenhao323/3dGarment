"""Estimate incompatible gather mass from frozen blind predictions only."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_inverse_gather import same_roles
from minimum_seam_radius import individual
from predict_inverse_gather import prior
from predict_seam_hits import policy
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from train_inverse_gather import GRID

from sewable.gen.stitch_program import compact, expand

ARMS = ("independent", "within")
RISKS = ("conditional", "marginal", "window", "uniform", "length", "residual")


def masks(donor, receiver, v, grid=GRID):
    # A common D must lie in both single-instruction intervals and
    # make the two receiver intervals intersect. Intervals on a line
    # have a joint point iff every pair intersects.
    a, A = donor
    b, B = receiver
    if not (0 <= a <= A and 0 <= b <= B and v > 0 and np.all(grid > 0)):
        raise ValueError("Invalid length or inverse ratio")
    lo = np.maximum(a, (b - 3) / grid)
    hi = np.minimum(A, (B + 3) / grid)
    solo = lo <= hi + 1e-8
    lower = np.maximum(lo, (b - 3) / v)
    upper = np.minimum(hi, (B + 3) / v)
    joint = solo & (lower <= upper + 1e-8) & (lower * np.abs(grid - v) <= 6 + 1e-8)
    return solo, joint


def risks(donor, receiver, raw, v, weights):
    z = np.array(weights, float)
    if (
        z.shape != GRID.shape
        or not np.all(np.isfinite(z))
        or z.min() < 0
        or abs(z.sum() - 1) > 1e-5
    ):
        raise ValueError("Invalid law")
    z /= z.sum()
    solo, joint = masks(donor, receiver, v)
    mass = float(z[solo].sum())
    conflict = solo & ~joint
    uniform = float(conflict.sum() / solo.sum()) if solo.any() else 1.0
    return {
        "conditional": float(z[conflict].sum() / mass) if mass else uniform,
        "marginal": float(z[~joint].sum()),
        "window": float(z[raw * np.abs(GRID - v) > 6].sum()),
        "uniform": uniform,
        "support": mass,
        "fallback": int(mass == 0),
        "length": raw,
    }


def predict(d, s, law):
    entry = d["independent"]["drawing"]
    if entry["status"] != "ok":
        if law["trace"]:
            raise ValueError("Invalid drawing has a law")
        return []
    obj = entry["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    rules = {}
    patterns = {}
    codes = []
    for m in ARMS:
        c, ev = policy(d, s, m)
        codes.append(c)
        rules[m] = expand(obj, c)
        patterns[m] = restore(p, **ev["step"])
    same_roles(codes + [law["rules"]["median"]])
    slots = [j for j, c in enumerate(codes[0]) if c]
    if slots != [v["index"] for v in law["trace"]]:
        raise ValueError("Wrong opening sequence")
    out = []
    for t in law["trace"]:
        j = t["index"]
        if t["side"] != codes[0][j][1]:
            raise ValueError("Wrong donor")
        a, b = [p.edge(tuple(k)) for k in rules[ARMS[0]][j][1:3]]
        length = float(a.length())
        if abs(length - t["donor_mm"]) > 1e-6:
            raise ValueError("Wrong length")
        box = [individual(e, 10.0)[1] for e in (a, b)]
        item = {"slot": j}
        for m in ARMS:
            op = rules[m][j]
            r = risks(*box, length, 1 / op[3], t["weights"])
            item[m] = {
                **r,
                "residual": float(residual(p, op)),
                "kept": int(residual(patterns[m], op) <= 3),
            }
        out.append(item)
    return out


def run(base, pred, law, out, first):
    part = "first" if first else "all"
    _, bf = prior(base)
    pm, pf = inputs(pred, part, "predict_gather_contrast")
    lm, lf = inputs(law, part, "predict_inverse_gather")
    if (
        pm["small"]
        or lm["small"]
        or not pm["base"] == lm["base"] == digest(base / "all/done.json")
        or not out.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Unpaired inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "predict_seam_hits",
                    "minimum_seam_radius",
                    "free_boundary_lengths",
                    "train_inverse_gather",
                    "predict_inverse_gather",
                    "grade_inverse_gather",
                )
            ),
            "pred": digest(pred / "protocol.json"),
            "law": digest(law / "protocol.json"),
            "base": pm["base"],
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {
            "source": stamp,
            "pred": digest(pred / part / "done.json"),
            "law": digest(law / part / "done.json"),
        },
    )
    files = {}
    total = 0
    for i in range(1, 9 if first else 501):
        f = out / f"case_{i:03d}.json"
        d = checked(base, bf, i)
        s = checked(pred, pf, i)
        l = checked(law, lf, i)
        if not s["base"] == l["base"] == bf[f.name]:
            raise ValueError("Different input")
        values = predict(d, s, l)
        total += len(values)
        record_json(
            f,
            {
                "rank": i,
                "source": stamp,
                "input": pf[f.name],
                "law": lf[f.name],
                "risk": values,
            },
        )
        files[f.name] = digest(f)
    if not first and total != 2408:
        raise ValueError("Changed proposals")
    print("predicted", total, flush=True)
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "pred", "law", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
