"""Measure closure-induced motion with and without panel registration."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from cross_closure_rules import NAMES, drawings
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_stitch_program import digest, record_json
from scipy.spatial.distance import pdist
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact

ROOTS = (*NAMES, "grade_geometry_controls", "draw_panel_vectors")
EDGES = (
    "free_equal",
    "free_separate",
    "equal_separate",
    "equal_ee",
    "separate_ss",
    "free_ee",
    "free_ss",
    "ee_ss",
)
FIELDS = ("coordinate", "translated", "rigid_lower")


def panel(x, y):
    if x.shape != y.shape or len(x) < 2 or x.shape[1] != 2:
        raise ValueError("Vertex indexing")
    d = y - x
    axis = d @ np.array([[1, 1], [1, -1]])
    return (
        float(np.max(np.sum(abs(d), axis=1))),
        float(0.5 * np.ptp(axis, axis=0).max()),
        float(0.5 * abs(pdist(x) - pdist(y)).max()),
    )


def measure(p, q):
    t, u, v = np.array(
        [panel(a.vertices, q.panels[k].vertices) for k, a in p.panels.items()]
    ).max(0)
    if (
        abs(t - displacement(p, q)) > 1e-6
        or t + 1e-6 < u
        or u + 1e-6 < v
        or not np.isfinite(t + u + v)
    ):
        raise ValueError("Inconsistent displacement")
    return dict(zip(FIELDS, (float(t), float(u), float(v)), strict=True))


def compare(src, free):
    if free["status"] != "ok":
        if any(v["drawing"]["status"] == "ok" for v in src.values()):
            raise ValueError("Changed rejection")
        return {}

    def parse(d):
        if d["geometry"]["stitches"] != free["geometry"]["stitches"]:
            raise ValueError("Changed edge order")
        return parse_output(compact(d["geometry"]), "geometry")[0]

    shapes = {"free": parse(free)}
    for start, e in src.items():
        shapes[start] = parse(e["drawing"])
        shapes[start[0] * 2] = restore(shapes[start], **e["solution"]["step"])
    result = {k: measure(*(shapes[j] for j in k.split("_"))) for k in EDGES}
    if any(result[k]["coordinate"] > 10.00001 for k in ("equal_ee", "separate_ss")):
        raise ValueError("Projection budget")
    return result


def report(rows):
    out = []
    for tag, seq in (
        ("all", rows),
        ("unseen", [r for r in rows if r["unseen"]]),
        *(
            (s, [r for r in rows if r["code"] == s])
            for s in ("gained", "lost", "both", "neither")
        ),
    ):
        if not seq:
            continue
        valid = [r["motion"] for r in seq if r["motion"]]
        for pair in EDGES:
            for metric in FIELDS:
                t = np.array([r[pair][metric] for r in valid])

                def microns(k, t=t):
                    return round(1000 * float(np.percentile(t, k))) if len(t) else -1

                out.append(
                    {
                        "support": tag,
                        "n": len(seq),
                        "drawn": len(t),
                        "pair": pair,
                        "metric": metric,
                        "above10": int((t > 10.00001).sum()),
                        "above20": int((t > 20.00001).sum()),
                        "median_um": microns(50),
                        "p95_um": microns(95),
                        "max_um": microns(100),
                    }
                )
    return {"moves.csv": out}


def run(roots, out, first):
    meta, locks = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, ROOTS, strict=True)), strict=True
    )
    if not out.resolve().is_relative_to(Path.home().resolve()) or [
        meta[2]["inputs"][j] for j in (0, 3, 1)
    ] != [digest(roots[j] / "protocol.json") for j in (0, 1, 3)]:
        raise ValueError("Different inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[2]["helpers"],
                **signature(
                    (
                        *ROOTS,
                        "cross_closure_rules",
                        "free_boundary_lengths",
                        "score_coupled_images",
                    )
                ),
            },
            "inputs": [digest(p / "all/done.json") for p in roots],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "measure_closure_motion")[1]
    seq = []
    files = {}
    codes = ("neither", "gained", "lost", "both")
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        hh = [h[f] for h in locks]
        d, s, g, v = [checked(r, h, i) for r, h in zip(roots, locks, strict=True)]
        if [g["input"][j] for j in (0, 3, 1)] != [hh[0], hh[1], hh[3]] or s[
            "base"
        ] != hh[3]:
            raise ValueError("Changed case")
        motion = compare(drawings(d, s), v["drafts"]["free"]["drawing"])
        a, b = [g["scores"][k] for k in ("equal", "separate")]
        if not a["valid"] == b["valid"] == bool(motion):
            raise ValueError("Unexpected failures")
        row = {
            "rank": i,
            "source": stamp,
            "input": hh,
            "motion": motion,
            "unseen": g["unseen"],
            "code": codes[2 * a["verified"] + b["verified"]],
        }
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        if not first and i <= 8 and files[f] != pilot[f]:
            raise ValueError("Changed pilot")
        seq.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, report(seq))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", type=Path, nargs=len(ROOTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
