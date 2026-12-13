"""Free only previously missed predicted seams to exchange their residuals."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from count_seam_hits import optimize
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from guard_cut_geometry import failures
from minimum_seam_radius import individual
from predict_inverse_gather import prior
from predict_seam_hits import ARMS, policy
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from shared_lengths import slopes
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges


def upper(p, op, e):
    if e <= 3:
        return e
    (a, A), (b, B) = [individual(p.edge(tuple(k)), 10.0)[1] for k in op[1:3]]
    lo, hi = slopes(op)
    return max(e, lo * A - b, B - hi * a) + 1e-5


def extend(p, ops, ev):
    q = restore(p, **ev["step"])
    before = np.array([residual(q, t) for t in ops])
    misses = int((before > 3).sum())
    row = {"reason": "complete", "misses": misses, "gain": 0, "event": ev}
    if not misses:
        return row
    caps = [upper(p, t, e) for t, e in zip(ops, before, strict=True)]
    try:
        sol = optimize(p, ops, caps)
        r = restore(p, sol)
    except (RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return {**row, "reason": "failed", "message": str(exc)}
    after = np.array([residual(r, t) for t in ops])
    if np.any((before <= 3) & (after > 3)) or np.any(
        after
        > np.maximum(caps, [2.99 if t[0] == "seam_equal" else 0 for t in ops]) + 1e-5
    ):
        return {**row, "reason": "numerical"}
    gain = misses - int((after > 3).sum())
    if gain <= 0:
        return {**row, "reason": "no_gain"}
    if _degenerate_edges(r, SolverConfig().min_edge_mm, p) or failures(r) - failures(p):
        return {**row, "reason": "guard"}
    return {
        **row,
        "reason": "accepted",
        "gain": gain,
        "event": {"status": "ok", "step": {"solution": sol, "factor": 1.0}},
    }


def predict(base, src):
    d = base["independent"]["drawing"]
    if d["status"] != "ok":
        return {
            m: {
                "reason": "invalid",
                "misses": 0,
                "gain": 0,
                "event": {"status": "generation_rejected"},
            }
            for m in ARMS
        }
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    cache = {}
    results = {}
    for m in ARMS:
        codes, ev = policy(base, src, m)
        if ev["status"] != "ok":
            raise ValueError("Expected frozen projection")
        key = compact([codes, ev])
        if key not in cache:
            ops = sorted(expand(obj, codes), key=lambda t: pair(*t[1:3]))
            cache[key] = extend(p, ops, ev)
        results[m] = cache[key]
    return results


def run(base, pred, out, first):
    part = "first" if first else "all"
    _, bf = prior(base)
    meta, pf = inputs(pred, part, "predict_gather_contrast")
    if (
        meta["small"]
        or meta["base"] != digest(base / "all/done.json")
        or not out.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Wrong input")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "count_seam_hits",
                    "predict_seam_hits",
                    "minimum_seam_radius",
                    "free_boundary_lengths",
                    "shared_lengths",
                    "guard_cut_geometry",
                )
            ),
            "base": meta["base"],
            "pred": digest(pred / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {"source": stamp, "input": digest(pred / part / "done.json")},
    )
    files = {}
    for i in range(1, 9 if first else 501):
        path = out / f"case_{i:03d}.json"
        src = checked(pred, pf, i)
        if src["base"] != bf[path.name]:
            raise ValueError("Wrong drawing")
        meta = {
            "source": stamp,
            "input": pf[path.name],
            "base": bf[path.name],
            "rank": i,
        }
        if not path.exists():
            record_json(path, {**meta, "results": predict(checked(base, bf, i), src)})
        row = read(path)
        if any(row[k] != v for k, v in meta.items()):
            raise ValueError("Wrong record")
        files[path.name] = digest(path)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
