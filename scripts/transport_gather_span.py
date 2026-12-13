"""Transfer predicted gather chord changes around closed panels without stretching ordinary seams."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from guard_cut_geometry import SCALES, failures
from predict_gather_span import RULES
from predict_inverse_gather import prior
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges


def shift(before, proposal, active, free):
    """Minimize gather vector error, then free correction, then squared displacement."""
    before, proposal = np.asarray(before, float), np.asarray(proposal, float)
    if (
        before.shape != proposal.shape
        or before.shape != (len(before), 2)
        or set(active) & set(free)
    ):
        raise ValueError("Invalid panel")
    dx = proposal - before
    if not np.isfinite(dx).all():
        raise ValueError("Invalid motion")
    diff = np.zeros_like(dx)
    want = np.roll(dx, -1, axis=0) - dx
    if active:
        diff[active] = want[active]
        sink = free or active
        diff[sink] -= diff.sum(0) / len(sink)
    moves = np.cumsum(diff, axis=0)
    moves -= moves.mean(0)
    return np.roll(moves, 1, axis=0)


def transfer(obj, new, rules):
    if obj["stitches"] != new["stitches"]:
        raise ValueError("Different stitches")
    active = {
        tuple(k) for op in expand(obj, rules) if op[0] == "gather" for k in op[1:3]
    }
    sewn = {tuple(k) for s in obj["stitches"] for k in s[:2]}
    if not active.issubset(sewn):
        raise ValueError("Not sewn")
    moves = {}
    counts = [0, 0, 0]
    for p, q in zip(obj["panels"], new["panels"], strict=True):
        if {k: v for k, v in p.items() if k != "verts"} != {
            k: v for k, v in q.items() if k != "verts"
        }:
            raise ValueError("Changed structure")
        name = p["name"]
        a = [i for i in range(len(p["verts"])) if (name, i) in active]
        if not a:
            continue
        f = [
            i
            for i, e in enumerate(p["edges"])
            if e[0] == "line" and (name, i) not in sewn
        ]
        counts[0 if f else (1 if len(a) > 1 else 2)] += len(a)
        h = shift(p["verts"], q["verts"], a, f)
        if abs(h).max() > 1e-8:
            moves[name] = h
    meta = {"edges": counts, "panels": len(moves), "eighths": 0, "max_um": 0}
    if not moves:
        return obj, meta
    pat = parse_output(compact(obj), "geometry")[0]
    issues = failures(pat)
    for s in SCALES:
        if not s:
            break
        candidate = deepcopy(obj)
        for p in candidate["panels"]:
            if p["name"] in moves:
                p["verts"] = (np.asarray(p["verts"]) + s * moves[p["name"]]).tolist()
        try:
            t = parse_output(compact(candidate), "geometry")[0]
        except ERRORS:
            continue
        if (
            _degenerate_edges(t, SolverConfig().min_edge_mm, pat)
            or failures(t) - issues
        ):
            continue
        if any(
            abs(pat.edge(k).length() - t.edge(k).length()) > 1e-6 for k in sewn - active
        ):
            raise ValueError("Ordinary edge moved nonrigidly")
        return candidate, {
            **meta,
            "eighths": round(8 * s),
            "max_um": round(
                1000 * s * max(abs(h).sum(1).max() for h in moves.values())
            ),
        }
    return obj, meta


def predict(base, src):
    entry = base["independent"]
    d = entry["drawing"]
    extra = src["contrast"]["drawing"]
    rules = {k: base["rules"][k] for k in RULES if k in base["rules"]}
    if src["rules"] != rules:
        raise ValueError("Changed roles")
    info = {"edges": [0, 0, 0], "panels": 0, "eighths": 0, "max_um": 0}
    if d["status"] == "ok" and extra["status"] == "ok":
        new, info = transfer(d["geometry"], extra["geometry"], rules["independent"])
        if info["eighths"]:
            revised = {"status": "ok", "geometry": new}
            return {
                "drawing": revised,
                "solutions": solve(revised, rules),
                "info": info,
            }
    return {
        "drawing": d,
        "solutions": {k: entry["solutions"][k] for k in RULES},
        "info": info,
    }


def run(base, pred, out, first):
    part = "first" if first else "all"
    n = 8 if first else 500
    _, bf = prior(base)
    meta, pf = inputs(pred, part, "predict_gather_span")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(pf) != n
        or meta["small"]
        or meta["base"] != digest(base / "all/done.json")
    ):
        raise ValueError("Invalid inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "predict_gather_span",
                    "compare_vertex_transfer",
                    "draw_port_stream",
                    "free_boundary_lengths",
                    "predict_receiver",
                    "score_stitch_program",
                    "direct_gather_mode",
                    "guard_cut_geometry",
                    "free_pair_readout",
                )
            ),
            "base": meta["base"],
            "input": digest(pred / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {"source": stamp, "input": digest(pred / part / "done.json")},
    )
    files = {}
    for i in range(1, n + 1):
        f = out / f"case_{i:03d}.json"
        b, v = [checked(root, seal, i) for root, seal in ((base, bf), (pred, pf))]
        if v["base"] != bf[f.name]:
            raise ValueError("Unpaired generation")
        record_json(
            f,
            {
                "rank": i,
                "source": stamp,
                "base": bf[f.name],
                "input": pf[f.name],
                **predict(b, v),
            },
        )
        files[f.name] = digest(f)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "pred", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
