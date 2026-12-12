"""Measure generated geometry at fixed prefix correspondences and after independent rematching."""

import argparse
from pathlib import Path

import numpy as np
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from predict_stitch_vertex import ARMS
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from solve_shared_lengths import groups
from summarize_visual_mates import interval, write

from sewable.eval.metrics import panel_iou_cd, stitch_f1
from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact

KEYS = (
    "valid",
    "cut_fail",
    "complete",
    "iou_ppm",
    "f1_ppm",
    "matched",
    "over",
    "fixed_over",
    "fixed_pass",
    "fixed_gain",
    "fixed_loss",
    "clean",
    "stable",
)
TESTS = (
    "complete",
    "iou_ppm",
    "f1_ppm",
    "matched",
    "over",
    "fixed_over",
    "fixed_pass",
    "cut_fail",
    "clean",
)
PAIRS = (
    ("local", "prefix"),
    ("paired", "prefix"),
    ("paired", "local"),
    ("program", "prefix"),
    ("program", "paired"),
    ("program", "measured"),
    ("measured", "paired"),
)


def compare(p, ops):
    return {i for i, op in enumerate(ops) if residual(p, op) > 3}


def grade(d, gt, truth, anchor):
    if d["status"] != "ok":
        if d["status"] not in ("limit", "generation_rejected"):
            raise ValueError("Unknown status")
        return dict.fromkeys(KEYS, 0), None, None
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    shape = panel_iou_cd(p, gt)
    f = stitch_f1(p, gt, matching=shape)
    g, info = intent_transfer(p, gt, truth, matching=shape)
    ops = matched_ops(g)
    if info["n_declared"] or not len(ops) == info["n_gt_match"] <= f["tp"]:
        raise ValueError("Wrong reference transfer")
    over = compare(p, ops)
    complete = int(len(ops) == len(p.stitches) == len(gt.stitches) > 0)
    cut = int(bool(failures(p)))
    trace = {"ops": ops, "correspondence": info["per_stitch"], "bad": sorted(over)}
    fixed = anchor if anchor is not None else trace
    current = compare(p, fixed["ops"])
    before = set(fixed["bad"])
    z = {
        "valid": 1,
        "cut_fail": cut,
        "complete": complete,
        "iou_ppm": round(1e6 * shape["iou_mean"]),
        "f1_ppm": round(1e6 * f["f1"]),
        "matched": len(ops),
        "over": len(over),
        "fixed_over": len(current),
        "fixed_pass": len(fixed["ops"]) - len(current),
        "fixed_gain": len(before - current),
        "fixed_loss": len(current - before),
        "clean": int(complete and not cut and not over),
        "stable": int(info["per_stitch"] == fixed["correspondence"]),
    }
    trace["fixed_bad"] = sorted(current)
    return z, trace, p


def evaluate(i, c, d, old):
    if not d["rank"] == old["rank"] == i:
        raise ValueError("Changed rank")
    gt, truth = reference(c)
    row = {"rank": i, "unseen": old["unseen"], "trace": {}}
    anchor = None
    for m in ARMS:
        stats, trace, _ = grade(d[m], gt, truth, anchor)
        if m == "prefix":
            if any(
                stats[k] != old[m][k]
                for k in ("valid", "complete", "iou_ppm", "f1_ppm")
            ):
                raise ValueError("Prefix grade changed")
            anchor = trace
        if stats["valid"]:
            if (
                anchor is None
                or d[m]["geometry"]["stitches"] != d["prefix"]["geometry"]["stitches"]
            ):
                raise ValueError("Different generated pairs")
            if (
                stats["fixed_over"]
                != len(anchor["bad"]) - stats["fixed_gain"] + stats["fixed_loss"]
            ):
                raise ValueError("Lost reference seam")
        row[m] = stats
        row["trace"][m] = trace
    return row


def summarize(rows):
    summary = []
    contrasts = []
    for tag, g in groups(rows):
        for m in ARMS:
            counts = {k: sum(r[m][k] for r in g) for k in KEYS}
            for k in ("iou_ppm", "f1_ppm"):
                counts[k] = round(counts[k] / len(g))
            summary.append({"support": tag, "n": len(g), "method": m, **counts})
        for a, b in PAIRS:
            delta = np.array(
                [
                    [
                        (r[a][k] - r[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in TESTS
                    ]
                    for r in g
                ]
            )
            contrasts.extend(
                effect(tag, a, b, k, z, ci)
                for k, z, ci in zip(TESTS, delta.T, interval(delta), strict=True)
            )
    return summary, contrasts


def run(paired, refs, blind, prior, pred, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    seal = read(pred / part / "done.json")
    meta = read(pred / "protocol.json")
    ctrl = read(prior / "done.json")
    cfg = read(prior / "protocol.json")
    n = 8 if first else 500
    if (
        meta["paired"] != digest(paired / "paired.json")
        or meta["blind"] != digest(blind / "done.json")
        or meta["code"] != digest(Path(__file__).with_name("predict_stitch_vertex.py"))
        or meta["helpers"] != signature(meta["helpers"])
        or (meta["small"] and not first)
        or seal["source"] != digest(pred / "protocol.json")
        or len(seal["files"]) != n
        or ctrl["source"] != digest(prior / "protocol.json")
        or cfg["code"] != digest(Path(__file__).with_name("score_remaining_counts.py"))
        or cfg["diagnostic"] != digest(blind.parent / "diagnostic/done.json")
        or read(blind.parent / "diagnostic/protocol.json")["blind"] != meta["blind"]
    ):
        raise ValueError("Different generation or reference run")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "input": seal["source"],
            "prior": digest(prior / "done.json"),
            "refs": digest(refs),
            "helpers": signature(
                (
                    "score_coupled_images",
                    "score_stitch_program",
                    "guard_cut_geometry",
                    "repair_rectangular_panels",
                    "score_joint_runs",
                    "solve_shared_lengths",
                    "summarize_visual_mates",
                )
            ),
            "checks": {
                s: digest(Path("sewable/eval") / s)
                for s in ("metrics.py", "sewability.py")
            },
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, c in enumerate(cohort(paired, refs)[:n], 1):
        name = f"case_{i:03d}.json"
        if ctrl["files"][name] != digest(prior / name) or seal["files"][name] != digest(
            pred / name
        ):
            raise ValueError("Unsealed row")
        old = read(prior / name)
        d = read(pred / name)
        if old["source"] != ctrl["source"] or d["source"] != seal["source"]:
            raise ValueError("Wrong inputs")
        path = out / name
        if not path.exists():
            row = evaluate(i, c, d, old)
            record_json(
                path, {"source": stamp, "prediction": seal["files"][name], **row}
            )
        row = read(path)
        if (
            row["rank"] != i
            or row["source"] != stamp
            or row["unseen"] != old["unseen"]
            or row["prediction"] != seal["files"][name]
        ):
            raise ValueError("Wrong grade")
        files[name] = digest(path)
        rows.append(row)
        if i % 25 == 0:
            print(i, flush=True)
    folder = out / part
    folder.mkdir(exist_ok=True)
    table, contrasts = summarize(rows)
    for name, items in (("summary.csv", table), ("contrasts.csv", contrasts)):
        write(folder / name, items)
        files[part + "/" + name] = digest(folder / name)
    record_json(folder / "done.json", {"source": stamp, "files": files})
    print("complete", len(rows), len(table), len(contrasts), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "blind", "prior", "pred", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
