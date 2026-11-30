"""Trace the scored native hem back to the same material edges on the input mesh."""

import argparse
import pickle
from collections import Counter
from pathlib import Path

import igl
import numpy as np

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save
from test_skirt_boundary_evidence import boundary_loops


def audit(path, measured):
    v, f = igl.read_triangle_mesh(str(path))
    stem = path.stem.removesuffix("_sim")
    box = path.with_name(stem + "_boxmesh.obj")
    w, g = igl.read_triangle_mesh(str(box))
    if w.shape != v.shape or not np.array_equal(f, g):
        raise ValueError("Rest and draped topology differ")
    labels = path.with_name(stem + "_sim_segmentation.txt").read_text().splitlines()
    if len(labels) != len(v):
        raise ValueError("Panel labels do not match native vertices")
    # Only use original lengths emitted locally by this target's native mesher.
    with path.with_name(stem + "_orig_lens.pickle").open("rb") as stream:
        overrides = {tuple(sorted(k)): val for k, val in pickle.load(stream).items()}
    v *= 10
    bottom = boundary_loops((v, f), with_geometry=True)[0]
    if not bottom["simple"] or abs(bottom["length_mm"] - measured) > 1e-5:
        raise ValueError("Native mesh lookup disagrees with the registered measurement")
    unique, first, count = np.unique(v, axis=0, return_index=True, return_counts=True)
    ids = {tuple(x): int(i) for x, i, n in zip(unique, first, count) if n == 1}
    lengths = Counter()
    material = []
    for a, b in bottom["segments"]:
        i, j = ids[tuple(a)], ids[tuple(b)]
        key = tuple(sorted((i, j)))
        rest = 10 * overrides.get(key, np.linalg.norm(w[i] - w[j]))
        panels = sorted({labels[k] for k in (i, j) if not labels[k].startswith("stitch_")})
        lengths["+".join(panels) or "stitch"] += np.linalg.norm(b - a)
        material.append(rest)
    return {"target": digest(path), "rest_mesh": digest(box), "rest_mm": float(sum(material)),
            "draped_mm": measured, "by_panel_mm": dict(lengths)}


def run(targets, out):
    save(out / "protocol.json", {"targets": digest(targets / "protocol.json"), "source": digest(Path(__file__))})
    for gid in read(targets / "protocol.json")["ids"]:
        sid = gid.split("__")[-1]
        trace = read(targets / sid / "trace.json")
        rows = []
        for obs in trace["observations"]:
            if "hem_mm" not in obs:
                continue
            truth, repeat = obs["truth"], obs["repeat"]
            sim = read(targets / sid / truth / str(repeat) / "result.json")
            checked = audit(Path(sim["drape"]["final_mesh"]), obs["hem_mm"])
            rows.append(dict(truth=truth, repeat=repeat, flat_mm=trace["candidate_hems_mm"][truth], **checked))
        save(out / (sid + ".json"), {"id": gid, "rows": rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--targets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.targets, args.out)
