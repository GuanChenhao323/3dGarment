"""Measure the geometric cost of fixing panel correspondence on supplied actions."""

import argparse
import json
from pathlib import Path

import numpy as np
from anonymous_pattern import name
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature

from sewable.eval.metrics import _geoms, _match_geoms, chamfer_2d, stitch_f1
from sewable.gen.stitch_program import compact


def gap(pairs, identity, cost):
    if (
        not pairs
        or len(pairs) != len(identity)
        or {x for x, y, c in pairs} != set(identity)
        or {y for x, y, c in pairs} != set(identity.values())
    ):
        raise ValueError("Partial assignment")
    swap = [x for x, y, c in pairs if identity[x] != y]
    opt = sum(c for x, y, c in pairs)
    locked = sum(cost[x] for x in identity)
    if not np.isfinite([opt, locked]).all() or locked < opt - 1e-6:
        raise ValueError("Inconsistent assignment cost")
    return {
        "panels": len(pairs),
        "swapped": len(swap),
        "opt_um": round(1000 * opt / len(pairs)),
        "fixed_um": round(1000 * locked / len(pairs)),
        "swap_gap_um": round(1000 * (locked - opt) / len(swap)) if swap else 0,
    }


def check(row, ref):
    raw = row["entry"]["drawing"]["geometry"]
    pred = parse_output(compact(raw), "geometry")[0]
    gt = reference(ref)[0]
    original = json.loads(ref["geometry_text"])["panels"]
    identity = {name(i): p["name"] for i, p in enumerate(original)}
    p, t = (_geoms(z, 2.0, "centroid") for z in (pred, gt))
    match = _match_geoms(p, t, None)
    lookup = {v.name: v.samples for v in t}
    costs = {g.name: chamfer_2d(g.samples, lookup[identity[g.name]]) for g in p}
    result = gap(match["pairs"], identity, costs)
    fixed = {"pairs": [(k, v, costs[k]) for k, v in identity.items()]}
    for m, assignment in (("independent", match), ("fixed", fixed)):
        v = stitch_f1(pred, gt, matching=assignment)
        result[m] = int(v["tp"] == v["n_gt"] == v["n_pred"] > 0)
        if m == "independent" and (
            round(1e6 * v["f1"]) != row["replay"]["raw"]["f1_ppm"]
            or result[m] != row["replay"]["raw"]["complete"]
        ):
            raise ValueError("Changed independent mapping")
    return result


def table(rows):
    valid = [r for r in rows if r["valid"]]
    out = []
    for k, h in (
        ("valid", valid),
        ("swapped", [r for r in valid if r["swapped"]]),
        ("recovered", [r for r in valid if r["fixed"] > r["independent"]]),
    ):
        if not h:
            continue
        d = np.array([r["swap_gap_um"] for r in h])
        out.append(
            {
                "support": "unseen",
                "n": len(rows),
                "subset": k,
                "cases": len(h),
                **{
                    z: sum(r[z] for r in h)
                    for z in ("independent", "fixed", "panels", "swapped")
                },
                **{
                    z: round(np.mean([r[z] for r in h])) for z in ("opt_um", "fixed_um")
                },
                "gap_median_um": round(np.median(d)),
                "gap_p90_um": round(np.quantile(d, 0.9)),
                "at_most_1mm": int(sum(d <= 1000)),
            }
        )
    return {"cost.csv": out}


def run(paired, refs, replay, out, first):
    part = "first" if first else "all"
    meta, files = inputs(replay, part, "replay_unseen_actions")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["refs"] != digest(refs)
        or meta["program"] != digest(paired / "program.val.jsonl")
    ):
        raise ValueError("Changed source")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta["helpers"],
                **signature(("score_stitch_program", "replay_unseen_actions")),
            },
            "metrics": digest(Path("sewable/eval/metrics.py")),
            "input": digest(replay / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    dst = {}
    for i, ref in enumerate(cohort(paired, refs), 1):
        f = out / f"case_{i:03d}.json"
        if f.name not in files:
            continue
        r = checked(replay, files, i)
        row = {
            "source": stamp,
            "rank": i,
            "input": files[f.name],
            "valid": r["given"]["valid"],
        }
        if row["valid"]:
            row.update(check(r, ref))
        record_json(f, row)
        rows.append(row)
        dst[f.name] = digest(f)
    if len(rows) != (8 if first else 111):
        raise ValueError("Wrong population")
    finish(out, part, dst, table(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "replay", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
