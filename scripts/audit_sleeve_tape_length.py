"""Trace a selected held-out sleeve seam through its draft, solver rest data and drape."""

import argparse
import csv
import itertools
import pickle
from pathlib import Path

import numpy as np
import yaml
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from native_stitch_indices import load_indexed_native
from test_draped_underarm_tape import locate, outer_key, underarm_key
from trace_draped_seams import labeled_curves, read_obj


def trace(parent, sid, key, i, expected):
    spec = parent / (sid + "_specification.json")
    record = read(parent / str(i) / "result.json")
    if record["protocol"]["spec_sha256"] != digest(spec):
        raise ValueError("Wrong draft")
    path = Path(record["drape"]["final_mesh"])
    if digest(path) != expected:
        raise ValueError("Wrong archived mesh")
    data = read(spec)
    idx = locate(data, key)
    cut, stitches = load_indexed_native(data)
    stitch = stitches[idx]
    lengths = {r[0]: cut.edge(r).length() for r in (stitch.a, stitch.b)}
    v, faces = read_obj(path)
    w, g = read_obj(path.with_name(sid + "_boxmesh.obj"))
    if len(w) != len(v) or not np.array_equal(faces, g):
        raise ValueError("Different material topology")
    label = f"stitch_{idx}"
    labels = path.with_name(sid + "_sim_segmentation.txt").read_text().splitlines()
    selected = [label if label in line.split(",") else "" for line in labels]
    ids = labeled_curves(np.arange(len(v))[:, None], faces, None, selected)[idx].ravel()
    # These overrides are the native mesher's own persisted rest lengths in cm.
    with path.with_name(sid + "_orig_lens.pickle").open("rb") as f:
        overrides = {
            tuple(sorted(k)): 10 * float(val) for k, val in pickle.load(f).items()
        }
    segments = [tuple(sorted(pair)) for pair in itertools.pairwise(ids)]
    rest = sum(overrides.get((a, b), np.linalg.norm(w[a] - w[b])) for a, b in segments)
    draped = np.linalg.norm(np.diff(v[ids], axis=0), axis=1).sum()
    return {
        "front_flat_mm": lengths["right_sleeve_f"],
        "back_flat_mm": lengths["right_sleeve_b"],
        "segments": len(segments),
        "overridden": sum(x in overrides for x in segments),
        "rest_mm": rest,
        "draped_mm": draped,
        "drift_mm": draped - rest,
    }


def run(a):
    views = read(a.root / "images/summary.json")
    used = {
        gid
        for folder in ("field_interior_replay", "midpoint_replication/fields")
        for gid in read(a.root / folder / "protocol.json")["cases"]
    }
    gid = sorted(set(views) - used)[a.rank - 1]
    sid = gid.split("__")[-1]
    folder = a.dataset.joinpath(*gid.split("__"))
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    src = read(a.root / "references" / sid / "gather" / (sid + "_specification.json"))
    lower = underarm_key(src, arm)
    for name, key in (("underarm", lower), ("outer", outer_key(src, lower))):
        for action in ("plain", "gather", "repair", "keep"):
            parent = (
                a.root
                / ("references" if action in ("plain", "gather") else "candidates")
                / sid
                / action
            )
            for i in range(2):
                yield {
                    "design": a.rank,
                    "seam": name,
                    "action": action,
                    "repeat": i,
                    **trace(
                        parent,
                        sid,
                        key,
                        i,
                        views[gid]["renders"][action + str(i)]["mesh"],
                    ),
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dataset", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--rank", type=int, choices=range(1, 5), required=True)
    a = p.parse_args()
    rows = list(run(a))
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
