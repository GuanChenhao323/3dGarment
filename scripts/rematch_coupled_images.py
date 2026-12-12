"""Reassign panel and edge matches after solving, independently of the frozen endpoint."""

import argparse
from pathlib import Path

import numpy as np
from couple_image_drawings import ARMS
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_given_incidence import bad
from score_stitch_program import matched_ops, parse_output, reference
from summarize_visual_mates import write

from sewable.eval.metrics import panel_iou_cd, stitch_f1
from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact

MODES = ("independent", "coupled")
FIELDS = ["iou_ppm", "f1_ppm", "cd_um", "post_matched", "same_match", "lost", "gained", "reassigned", "post_complete", "post_directed", "stable_directed", "stable_cut"]


def changes(prev, now):
    def links(seq):
        return {r["stitch"]: r["gt"] for r in seq if r["gt"] is not None}

    a, b = links(prev), links(now)
    common = a.keys() & b.keys()
    same = sum(a[k] == b[k] for k in common)
    return {
        "post_matched": len(b),
        "same_match": same,
        "lost": len(a.keys() - b.keys()),
        "gained": len(b.keys() - a.keys()),
        "reassigned": len(common) - same,
    }


def restore(obj, trace, oracle):
    p = parse_output(compact(obj), "geometry")[0]
    for k, vertices in trace["vertices"].items():
        p.panels[k].vertices[:] = np.asarray(vertices, float)
        p.panels[k].sync_edges()
    if sorted(bad(p, oracle)) != trace["bad"]:
        raise ValueError("Failed to recover original endpoints")
    return p


def audit(q, gt, truth, initial):
    shape = panel_iou_cd(q, gt)
    f = stitch_f1(q, gt, matching=shape)
    grade, info = intent_transfer(q, gt, truth, matching=shape)
    ops = matched_ops(grade)
    counts = changes(initial, info["per_stitch"])
    if info["n_declared"] or not (
        len(ops) == counts["post_matched"] == info["n_gt_match"] <= f["tp"]
    ):
        raise ValueError("Missing independent check")
    complete = int(len(ops) == len(q.stitches) == len(gt.stitches) > 0)
    after = sorted(bad(q, ops))
    score = {
        **counts,
        "post_complete": complete,
        "post_directed": int(complete and not after),
        "iou_ppm": round(1e6 * shape["iou_mean"]),
        "f1_ppm": round(1e6 * f["f1"]),
        "cd_um": round(1000 * shape["cd_mm_mean"]),
    }
    return score, {"correspondence": info["per_stitch"], "bad": after, "oracle": ops}


def rematch(i, raw, base, panels, new, ref):
    gt, truth = reference(ref)
    out = []
    trace = {}
    cache = {}
    initial = base["trace"]["correspondence"]
    for mode in MODES:
        record = new if mode == "coupled" else base
        scores = {r["method"]: r for r in record["rows"]}
        for m in ARMS:
            r = scores[m]
            if r["rank"] != i or raw["rank"] != i or panels["rank"] != i:
                raise ValueError("Mismatched designs")
            valid = (
                int(r["status"] in ("ok", "no_match"))
                if mode == "independent"
                else r["valid"]
            )
            row = {
                "mode": mode,
                "rank": i,
                "method": m,
                "valid": valid,
                **dict.fromkeys(FIELDS, 0),
            }
            out.append(row)
            if not valid:
                continue
            obj = (
                raw["geometry"]
                if mode == "independent"
                else panels["variants"][m]["geometry"]
            )
            q = restore(obj, record["trace"][m], base["trace"]["oracle"])
            # Each case has fixed edge tokens and topology. Do not share cache across designs.
            signature = tuple((k, v.vertices.tobytes()) for k, v in q.panels.items())
            if signature not in cache:
                cache[signature] = audit(q, gt, truth, initial)
            values, check = cache[signature]
            if mode == "independent" and any(
                values[k] != round(float(r[src]) * scale)
                for k, src, scale in (
                    ("iou_ppm", "iou", 1e6),
                    ("f1_ppm", "f1", 1e6),
                    ("cd_um", "cd_mm", 1000),
                )
            ):
                raise ValueError("Original shape metrics changed")
            if (
                values["lost"] + values["same_match"] + values["reassigned"]
                != r["matched"]
            ):
                raise ValueError("Wrong original correspondence")
            stable = int(
                r["directed"]
                and values["post_directed"]
                and values["same_match"] == r["matched"]
            )
            row.update(
                **values, stable_directed=stable, stable_cut=stable * (1 - r["t1_fail"])
            )
            trace[mode + "_" + m] = check
    return out, trace


def run(paired, refs, draw, old, panels, score, out, pilot):
    meta = read(score / "protocol.json")
    if (
        digest(paired / "paired.json") != meta["paired"]
        or digest(old / "scores.csv") != meta["old"]
        or digest(panels / "protocol.json") != meta["panels"]
        or digest(old / "protocol.json") != meta["baseline"]
        or digest(draw / "predictions.json")
        != read(draw / "protocol.json")["predictions"]
        or any(
            digest(Path(k)) != v
            for k, v in read(old / "protocol.json")["scripts"].items()
        )
    ):
        raise ValueError("Wrong frozen inputs")
    data = cohort(paired, refs)
    inputs = read(draw / "predictions.json")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "score": digest(score / "protocol.json"),
            "draw": digest(draw / "protocol.json"),
        },
    )
    table = []
    for i in range(1, 1 + (8 if pilot else 500)):
        name = f"case_{i:03d}.json"
        path = out / name
        h = [digest(d / name) for d in (old, panels, score)]
        if not path.exists():
            new = read(score / name)
            if h[:2] != new["hashes"]:
                raise ValueError("Changed source")
            rows, evidence = rematch(
                i,
                inputs[i - 1],
                read(old / name),
                read(panels / name),
                new,
                data[i - 1],
            )
            record_json(path, {"hashes": h, "rows": rows, "trace": evidence})
        saved = read(path)
        if saved["hashes"] != h or [
            (r["rank"], r["mode"], r["method"]) for r in saved["rows"]
        ] != [(i, mode, m) for mode in MODES for m in ARMS]:
            raise ValueError("Incomplete checkpoint")
        table.extend(saved["rows"])
        if i % 10 == 0:
            print(i, flush=True)
    write(out / ("pilot.csv" if pilot else "scores.csv"), table)
    print("complete", len(table))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "old", "panels", "score", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
