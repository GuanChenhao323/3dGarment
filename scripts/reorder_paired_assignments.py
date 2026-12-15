"""Change only Hungarian row/column order under one schedule shared by all policies."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from assignment_envelope import TOL
from bound_paired_assignments import DRAW, scores
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_controls import references
from paired_endpoint import DEVELOPMENT, PLAN, cohort, locked
from predict_stitch_program import collect, digest, record_json
from resolve_paired_assignments import METHODS
from scipy.optimize import linear_sum_assignment
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import solve_local

from sewable.eval.metrics import _geoms, chamfer_2d
from sewable.gen.stitch_program import ARMS, compact

ORDERS = (
    "original",
    "reverse_pred",
    "reverse_target",
    "reverse_both",
    *(f"shuffle_{i:02d}" for i in range(16)),
)


def maps(c, rank):
    c = np.asarray(c, dtype=float)
    if c.ndim != 2 or min(c.shape) < 1 or not np.isfinite(c).all():
        raise ValueError("Invalid costs")
    a, b = map(np.arange, c.shape)
    optimum = float(c[linear_sum_assignment(c)].sum())
    for name in ORDERS:
        if name.startswith("shuffle"):
            seed = int(name.split("_")[1])
            x, y = (
                np.random.default_rng([1215, rank, seed, axis]).permutation(v)
                for axis, v in enumerate((a, b))
            )
        else:
            x = a[::-1] if name in ("reverse_pred", "reverse_both") else a
            y = b[::-1] if name in ("reverse_target", "reverse_both") else b
        rows, cols = linear_sum_assignment(c[np.ix_(x, y)])
        u, v = x[rows], y[cols]
        if abs(float(c[u, v].sum()) - optimum) > TOL:
            raise ValueError("Nonoptimal reordered solution")
        yield name, tuple(sorted(zip(u.tolist(), v.tolist(), strict=True)))


def replay(rank, arm, text, target, item, bounds):
    keys = METHODS[arm]
    obs = {k: bounds[k]["observed"] for k in keys}
    if all(bounds[k]["low"] == bounds[k]["high"] for k in keys):
        return {name: obs for name in ORDERS}
    p, ops, _ = parse_output(text, arm)
    if arm == "geometry":
        drawings = {"raw": p}
        for k in ("equal", "procedure"):
            v = item["variants"][k]
            if "owner" in v:
                v = item["variants"][v["owner"]]
            if v["status"] != "ok":
                raise ValueError("Missing projected output")
            drawings[k] = solve_local(p, v["operations"])
    else:
        drawings = {"program": solve_local(p, ops)}
    a, b = (_geoms(t, 2.0, "centroid") for t in (p, target[0]))
    cost = [[chamfer_2d(x.samples, y.samples) for y in b] for x in a]
    cached = {}
    result = {}
    for name, edges in maps(cost, rank):
        if edges not in cached:
            m = {"pairs": [(a[i].name, b[j].name, cost[i][j]) for i, j in edges]}
            values = scores(p, target, drawings, m)
            cached[edges] = {k: values[k] for k in keys}
        row = cached[edges]
        if (name == "original" and row != obs) or any(
            not bounds[k]["low"] <= row[k] <= bounds[k]["high"] for k in keys
        ):
            raise ValueError("Outside sealed bounds")
        result[name] = row
    return result


def summarize(rows):
    counts = []
    for name in ORDERS:
        totals = {}
        for k in ("raw", "equal", "procedure", "program"):
            values = [(r["original"][k], r[name][k]) for r in rows]
            totals[k] = sum(b for _, b in values)
            totals[k + "_gain"] = sum(b > a for a, b in values)
            totals[k + "_loss"] = sum(b < a for a, b in values)
        counts.append({"order": name, "n": len(rows), **totals})
    return {"orders.csv": counts}


def run(validation, refs, draw, prior, resolved, out, first):
    part = "first" if first else "all"
    pm, pf = inputs(prior, "all", "bound_paired_assignments")
    rm, rf = inputs(resolved, "all", "resolve_paired_assignments")
    stamp = locked(validation / "graded.json", DEVELOPMENT)
    data = locked(
        validation / "inputs.json", locked(validation / "plan.json", PLAN)["inputs"]
    )
    cohort(data, "val", 500)
    proof = locked(validation / "grade/protocol.json", stamp["protocol"])
    if (
        pm["validation"] != DEVELOPMENT
        or rm["prior"] != digest(prior / "protocol.json")
        or digest(refs) != proof["reference"]
        or digest(draw / "all/done.json") != DRAW
        or not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
    ):
        raise ValueError("Development only")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    texts = {}
    for j, a in enumerate(ARMS):
        spec, seq = collect(validation, a, data)
        if (
            spec != proof[a]
            or hashlib.sha256(compact(seq).encode()).hexdigest() != proof["texts"][j]
        ):
            raise ValueError("Changed answers")
        texts[a] = seq
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "prior": digest(prior / "all/done.json"),
            "resolved": digest(resolved / "all/done.json"),
            "helpers": signature(
                (
                    "resolve_paired_assignments",
                    "bound_paired_assignments",
                    "assignment_envelope",
                    "score_stitch_program",
                    "solve_local_seam_graph",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "reorder_paired_assignments")[1]
    bounds = {}
    for i in range(1, 501):
        row = checked(resolved, rf, i)
        base = checked(prior, pf, i)
        if row["input"] != pf[f"case_{i:03d}.json"] or any(
            row["result"][k]["observed"] != base[a]["observed"][k]
            for a in ARMS
            for k in METHODS[a]
        ):
            raise ValueError("Changed comparison")
        bounds[i] = row["result"]
    # Exercise a possible change on each arm before applying the schedules to all 500.
    affected = [
        i for i, r in bounds.items() if any(v["low"] != v["high"] for v in r.values())
    ]
    pilot = set(affected[:4] + affected[-4:])
    cases = [
        c
        for c in data["cases"]
        if c["rank"] in affected and (not first or c["rank"] in pilot)
    ]
    targets = references(cases, "val", refs)
    files = {}
    rows = []
    for i, b in bounds.items():
        if first and i not in pilot:
            continue
        name = f"case_{i:03d}.json"
        if old and i in pilot:
            obj = checked(out, old, i)
        else:
            result = {name: {} for name in ORDERS}
            if i in affected:
                target = reference(targets[data["cases"][i - 1]["garment_id"]])
                drawings = checked(draw, df, i)["drawings"]
            else:
                target = None
                drawings = dict.fromkeys(ARMS)
            for arm in ARMS:
                values = replay(i, arm, texts[arm][i - 1], target, drawings[arm], b)
                for tag, v in values.items():
                    result[tag].update(v)
            obj = {"rank": i, "source": h, "result": result}
            record_json(out / name, obj)
        files[name] = digest(out / name)
        rows.append(obj["result"])
    finish(out, part, files, summarize(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "refs", "draw", "prior", "resolved", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
