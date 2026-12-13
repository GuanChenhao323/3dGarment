"""Project the same blind median predictions with three alternative loss functions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from gather_regret import MODES, decode
from grade_inverse_gather import replay
from predict_inverse_gather import prior
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand


def ordered(obj, law):
    ops = expand(obj, law["rules"]["median"])
    weights = {t["index"]: t["weights"] for t in law["trace"]}
    order = sorted(range(len(ops)), key=lambda i: pair(*ops[i][1:3]))
    if set(weights) != {i for i, t in enumerate(ops) if t[0] == "gather"}:
        raise ValueError("Missing law")
    return [ops[i] for i in order], [weights.get(i) for i in order]


def project(task):
    path, meta, d, law, pilot = task
    if not path.exists():
        entry = d["independent"]["drawing"]
        median = law["solutions"]["median"]
        if not law["trace"]:
            if entry["status"] == "ok" and any(law["rules"]["median"]):
                raise ValueError("Missing gather")
            results = {m: median for m in MODES}
        else:
            obj = entry["geometry"]
            p = parse_output(compact(obj), "geometry")[0]
            replay(p, obj, d["rules"]["program"], law)
            ops, weights = ordered(obj, law)
            if pilot and decode(p, ops, weights, "median")[1] != median["step"]:
                raise ValueError("Changed point solution")
            results = {}
            for m in MODES:
                try:
                    _, step = decode(p, ops, weights, m)
                    results[m] = {"status": "ok", "step": step}
                except (RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    results[m] = {"status": "solver_failed", "reason": str(exc)}
        record_json(path, {**meta, "solutions": results})
    row = read(path)
    if any(row[k] != v for k, v in meta.items()) or set(row["solutions"]) != set(MODES):
        raise ValueError("Different sources")
    return path.name, digest(path)


def run(base, law, out, first, workers):
    part = "first" if first else "all"
    _, bf = prior(base)
    lm, lf = inputs(law, part, "predict_inverse_gather")
    if (
        lm["small"]
        or lm["base"] != digest(base / "all/done.json")
        or not out.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Changed source")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "gather_regret",
                    "predict_inverse_gather",
                    "grade_inverse_gather",
                    "train_inverse_gather",
                    "free_boundary_lengths",
                    "shared_lengths",
                    "guard_cut_geometry",
                    "minimum_seam_radius",
                )
            ),
            "law": digest(law / "protocol.json"),
            "base": lm["base"],
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / f"input_{part}.json",
        {"source": stamp, "input": digest(law / part / "done.json")},
    )
    jobs = []
    for i in range(1, 9 if first else 501):
        path = out / f"case_{i:03d}.json"
        l = checked(law, lf, i)
        if l["base"] != bf[path.name]:
            raise ValueError("Different proposal")
        meta = {
            "rank": i,
            "source": stamp,
            "input": lf[path.name],
            "base": bf[path.name],
        }
        jobs.append((path, meta, checked(base, bf, i), l, first))
    files = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (key, h) in enumerate(pool.map(project, jobs), 1):
            files[key] = h
            if i % 50 == 0:
                print(i, flush=True)
    finish(out, part, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "law", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2), default=1)
    run(**vars(ap.parse_args()))
