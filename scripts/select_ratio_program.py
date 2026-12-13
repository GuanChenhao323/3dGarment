"""Choose a projected program using only the generated drawing and model outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_stitch_program import digest, record_json
from ranked_ratios import GRID
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand


def decide(plan, stats):
    if not plan or plan[0] != "0" or len(set(plan)) != len(plan):
        raise ValueError("Invalid plan")
    a = plan[0]
    b = plan[1] if len(plan) > 1 else a
    initial = set(stats[a]["bad"])
    safe = [i for i in plan if set(stats[i]["bad"]) <= initial]
    return {
        "second": b,
        "count": b if len(stats[b]["bad"]) <= len(initial) else a,
        "subset": b if b in safe else a,
        "mass": max(safe, key=lambda i: stats[i]["mass"]),
    }


def mass(pdf, donor, receiver):
    if pdf.shape != GRID.shape or not np.isclose(pdf.sum(), 1) or (pdf < 0).any():
        raise ValueError("Invalid distribution")
    return float(pdf[np.abs(donor * GRID - receiver) <= 3].sum())


def score(p, geo, active, pdf, e):
    if e["solution"]["status"] != "ok":
        raise ValueError("Unexpected failure")
    q = restore(p, **e["solution"]["step"])
    if displacement(p, q) > 10.00001:
        raise ValueError("Changed budget")
    ops = expand(geo, e["codes"])
    bad = [j for j, o in enumerate(ops) if residual(q, o) > 3]
    hits = []
    for j, prob in zip(active, pdf, strict=True):
        _, a, b, _ = ops[j]
        hits.append(mass(prob, q.edge(tuple(a)).length(), q.edge(tuple(b)).length()))
    return {"bad": bad, "mass": float(sum(hits)), "terms": hits}


def select(s, d, r):
    path = s["paths"]["plain"]
    e = {"orthogonal": path["entries"][path["owners"]["separate"]], **d["entries"]}[
        d["owners"]["receiver"]
    ]
    if r["entries"]["0"] != {"codes": e["rules"], "solution": e["solution"]}:
        raise ValueError("Different median")
    plans = r["plans"]
    if set(r["entries"]) != {k for v in plans.values() for k in v}:
        raise ValueError("Incomplete list")
    if e["drawing"]["status"] != "ok":
        if (
            any(v != ["0"] for v in plans.values())
            or e["solution"]["status"] != "generation_rejected"
        ):
            raise ValueError("Changed rejection")
        stats = {"0": {"bad": [], "mass": 0.0, "terms": []}}
    else:
        geo = e["drawing"]["geometry"]
        p = parse_output(compact(geo), "geometry")[0]
        stats = {}
        for k, entry in r["entries"].items():
            if any(
                (x and x[:2]) != (y and y[:2])
                for x, y in zip(e["rules"], entry["codes"], strict=True)
            ):
                raise ValueError("Changed role")
            stats[k] = score(p, geo, r["active"], np.asarray(r.get("pdf", [])), entry)
    picks = {"median": "0"}
    for m, plan in plans.items():
        picks.update({m + "_" + j: v for j, v in decide(plan, stats).items()})
    return {"stats": stats, "picks": picks}


def run(source, draw, sets, out, first):
    roots = (source, draw, sets)
    names = ("draw_signed_feed", "draw_allocations", "project_ratio_sets")
    meta, locks = zip(
        *(inputs(p, "all", n) for p, n in zip(roots, names, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[2]["inputs"][1:] != hashes[:2]
    ):
        raise ValueError("Unpaired inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[2]["helpers"],
                **signature(
                    (
                        *names,
                        "score_coupled_images",
                        "free_boundary_lengths",
                        "solve_local_seam_graph",
                        "repair_rectangular_panels",
                    )
                ),
            },
            "inputs": hashes,
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        s, d, r = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if r["input"][1:] != hh[:2]:
            raise ValueError("Wrong case")
        row = {"rank": i, "source": stamp, "input": hh, **select(s, d, r)}
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "draw", "sets", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
