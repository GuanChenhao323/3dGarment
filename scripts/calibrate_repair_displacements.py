"""Calibrate the magnitude of frozen geometric repairs on separate training twins."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from itertools import islice
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import relations
from learn_paired_panel_repairs import (
    bounded_step,
    coordinates,
    features,
    implicated_edges,
    incident_slots,
    load,
    topology,
)
from prepare_recovered_drapes import record_json


def bins(delta):
    norm = np.linalg.norm(delta, axis=1)
    point = np.searchsorted([0.25, 0.75, 1.5, 3.0], norm)
    panel = np.searchsorted([0.4, 1.2], np.median(norm))
    return 5 * panel + point


def scales(stats):
    # Sum of delta dot truth / sum of squared delta minimizes squared coordinate error.
    # Pool energy equivalent to 25 one-mm proposals towards the geometry-only parent.
    stats = np.asarray(stats, dtype=float)
    pooled = stats.sum(axis=1)
    base = stats[:, :, 0].sum() / max(stats[:, :, 1].sum(), 1e-12)
    geometry = (pooled[:, 0] + 25 * base) / (pooled[:, 1] + 25)
    conditioned = (stats[:, :, 0] + 25 * geometry[:, None]) / (stats[:, :, 1] + 25)
    geometry, conditioned = np.clip(geometry, 0, 1), np.clip(conditioned, 0, 1)

    def scale(delta, active):
        idx = bins(delta)
        return geometry[idx] if active is None else conditioned[idx, active.astype(int)]

    return scale


def fit(a):
    models, meta = load(a.weights)
    previous = set(meta["designs"])
    used = set()
    stats = np.zeros((15, 2, 2))
    counts = np.zeros((15, 2), dtype=int)
    digest = hashlib.sha256()
    with ExitStack() as stack:
        files = [stack.enter_context(p.open()) for p in (a.clean, a.sparse, a.broad)]
        for lines in islice(zip(*files, strict=True), meta["limit"], None):
            rows = list(map(json.loads, lines))
            clean = rows[0]
            design = clean["design_id"]
            if any(
                r["id"] != clean["id"]
                or r["split"] != "train"
                or r["design_id"] != design
                for r in rows
            ):
                raise ValueError("Misaligned calibration streams")
            if (
                "__default_body__" not in clean["id"]
                or design in used
                or design in previous
            ):
                continue
            used.add(design)
            label = clean["messages"][-1]
            truth = relations(label["content"][0]["text"])
            ref = {
                p["name"]: (topology(p), coordinates(p))
                for p in json.loads(clean["geometry_text"])["panels"]
            }
            digest.update(json.dumps([clean["id"], label]).encode())
            for r in rows:
                if r["messages"][-1] != label or r["meta"].get("vocab") != clean[
                    "meta"
                ].get("vocab"):
                    raise ValueError("Calibration truth or encoding changed")
                digest.update(r["geometry_text"].encode() + b"\n")
                geo = json.loads(r["geometry_text"])
                panels = {p["name"]: p for p in geo["panels"]}
                implicated = implicated_edges(geo, truth)
                for name, key, xy, x, n in features(geo, {}):
                    if key not in models or ref[name][0] != key:
                        continue
                    panel = panels[name]
                    nv = len(panel["verts"])
                    ends = panel.get("ep", [(i, (i + 1) % nv) for i in range(nv)])
                    active = incident_slots(
                        name,
                        nv,
                        ends,
                        [{"quad": 1, "cubic": 2}.get(e[0], 0) for e in panel["edges"]],
                        implicated,
                    )
                    delta = bounded_step(x[:n], models[key]["geometry"])
                    index = bins(delta), active.astype(int)
                    np.add.at(
                        stats[:, :, 0], index, ((ref[name][1] - xy) * delta).sum(axis=1)
                    )
                    np.add.at(stats[:, :, 1], index, (delta**2).sum(axis=1))
                    np.add.at(counts, index, 1)
            if len(used) == a.designs:
                break
    if len(used) != a.designs:
        raise ValueError("Insufficient distinct calibration designs")
    record_json(
        a.out,
        {
            "stats": stats.tolist(),
            "counts": counts.tolist(),
            "designs": sorted(used),
            "digest": digest.hexdigest(),
            "weights": hashlib.sha256(a.weights.read_bytes()).hexdigest(),
        },
    )
    print(len(used), int(counts.sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "clean", "sparse", "broad", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--designs", type=int, default=1024)
    fit(p.parse_args())
