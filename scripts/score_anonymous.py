"""Grade unconstrained and grammar-masked anonymous image generations, keeping every failure."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from predict_stitch_program import digest, read, record_json
from rematch_coupled_images import audit, restore
from score_coupled_images import cohort
from score_incidence_rules import METHODS, evaluate
from score_stitch_program import reference
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import ARMS, compact
from sewable.gen.train import target_of

MODES = ("legal", "unmasked")
KEYS = (
    "valid",
    "generation_rejected",
    "relation_rejected",
    "solver_failed",
    "no_match",
    "exact",
    "novel",
    "t2",
    "strict",
    "complete",
    "directed",
    "stable_cut",
    "post_complete",
    "lost",
    "reassigned",
    "gained",
    "matched",
    "n_pred",
    "n_gt",
    "fixed",
    "harmed",
    "over",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
    "cd_um",
)
EFFECTS = (
    "valid",
    "exact",
    "t2",
    "complete",
    "directed",
    "stable_cut",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)
PAIRS = (
    [("program", "raw", "geometry", "raw")]
    + [
        ("program", "visual_program", "geometry", m)
        for m in ("raw", "equal", "visual_geometry")
    ]
    + [
        (a, "visual_program", a, m)
        for a in ARMS
        for m in ("raw", "equal", "visual_geometry", "declared")
    ]
)


def inventory(paired, pilot):
    path = paired / "geometry.train.jsonl"
    if digest(path) != read(paired / "paired.json")["train"]["geometry"]["sha256"]:
        raise ValueError("Training set changed")
    keys = set()
    seen = set()
    n = 128 if pilot else 10000
    for x in islice(records(path), n):
        if x["split"] != "train" or x["design_id"] in seen:
            raise ValueError("Mixed training set")
        seen.add(x["design_id"])
        keys.add(contour_key(*structure(json.loads(target_of(x)))))
    if len(seen) != n:
        raise ValueError("Missing designs")
    return seen, keys


def score(rank, drawing, rules, ref, library):
    rows, trace = evaluate(rank, drawing, rules, ref)
    valid = drawing["status"] == "ok"
    novelty = 0
    if valid:
        gt, truth = reference(ref)
        novelty = int(contour_key(*structure(drawing["geometry"])) not in library)
    stats = {}
    paths = {}
    for row in rows:
        m = row["method"]
        good = row["status"] in ("ok", "no_match")
        values = {k: int(row.get(k, 0)) for k in KEYS}
        for k in (
            "generation_rejected",
            "relation_rejected",
            "solver_failed",
            "no_match",
        ):
            values[k] = int(row["status"] == k)
        values.update(valid=int(good), novel=novelty)
        if good:
            obj = restore(drawing["geometry"], trace[m], trace["oracle"])
            result, remap = audit(obj, gt, truth, trace["correspondence"])
            for k, original, scale in (
                ("iou_ppm", "iou", 1e6),
                ("f1_ppm", "f1", 1e6),
                ("cd_um", "cd_mm", 1000),
            ):
                if result[k] != round(row[original] * scale):
                    raise ValueError("Final matches changed on replay")
            values.update({k: v for k, v in result.items() if k in KEYS})
            values["stable_cut"] = int(
                row["directed"]
                and result["post_directed"]
                and result["same_match"] == row["matched"]
                and not row["t1_fail"]
            )
            paths[m] = remap
        if (
            sum(
                values[k]
                for k in (
                    "valid",
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                )
            )
            != 1
        ):
            raise ValueError("Unrecognized outcome")
        stats[m] = values
    if set(stats) != set(METHODS):
        raise ValueError("Incomplete grading")
    return stats, {"raw_scores": rows, "trace": trace, "rematched": paths}


def summarize(data):
    if not data or [r["rank"] for r in data] != list(range(1, len(data) + 1)):
        raise ValueError("Unexpected cohort")
    table = []
    effects = []
    for subset in ("total", "seen", "unseen"):
        group = [
            x
            for x in data
            if subset == "total" or x["unseen"] == int(subset == "unseen")
        ]
        if not group:
            continue
        n = len(group)
        for mode in MODES:
            for arm in ARMS:
                for m in METHODS:
                    totals = {k: sum(x[mode][arm][m][k] for x in group) for k in KEYS}
                    for k in ("iou_ppm", "f1_ppm"):
                        totals[k] = round(totals[k] / n)
                    totals["cd_um"] = (
                        round(totals["cd_um"] / totals["valid"])
                        if totals["valid"]
                        else ""
                    )
                    table.append(
                        {
                            "support": subset,
                            "mode": mode,
                            "arm": arm,
                            "method": m,
                            "n": n,
                            **totals,
                        }
                    )
            for a, m, b, z in PAIRS:
                delta = np.array(
                    [
                        [
                            (x[mode][a][m][k] - x[mode][b][z][k])
                            / (1e6 if k.endswith("_ppm") else 1)
                            for k in EFFECTS
                        ]
                        for x in group
                    ]
                )
                for k, col, (avg, lo, hi) in zip(
                    EFFECTS, delta.T, interval(delta), strict=True
                ):
                    effects.append(
                        {
                            "support": subset,
                            "mode": mode,
                            "arm": a,
                            "method": m,
                            "control": b,
                            "baseline": z,
                            "metric": k,
                            "n": n,
                            "higher": int((col > 0).sum()),
                            "lower": int((col < 0).sum()),
                            "tied": int((col == 0).sum()),
                            "ppm": avg,
                            "lo_ppm": lo,
                            "hi_ppm": hi,
                        }
                    )
    return table, effects


def run(paired, refs, predictions, out, first):
    src = read(predictions / "protocol.json")
    if (
        src["paired"] != digest(paired / "paired.json")
        or src["code"] != digest(Path(__file__).with_name("predict_anonymous.py"))
        or src["parser"] != digest(Path(__file__).with_name("score_stitch_program.py"))
        or any(digest(predictions / name) != d for name, d in src["files"].items())
    ):
        raise ValueError("Prediction binding changed")
    train, keys = inventory(paired, src["pilot"])
    n = 32 if src["pilot"] else 500
    cases = cohort(paired, refs)[:n]
    if any(x["design_id"] in train for x in cases):
        raise ValueError("Validation overlap")
    unseen = [
        int(contour_key(*structure(json.loads(r["geometry_text"]))) not in keys)
        for r in cases
    ]
    if n == 500 and sum(unseen) != 111:
        raise ValueError("Wrong unseen split")
    sources = {}
    for arm in ARMS:
        for mode in MODES:
            root = predictions / arm / mode
            proposals = list(
                zip(read(root / "draw.json"), read(root / "rules.json"), strict=True)
            )
            if len(proposals) != n:
                raise ValueError("Lost predictions")
            sources[arm, mode] = proposals
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "inputs": digest(predictions / "protocol.json"),
            "refs": digest(refs),
            "code": digest(Path(__file__)),
            "sources": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "score_incidence_rules",
                    "solve_local_seam_graph",
                    "rematch_coupled_images",
                    "stitch_topology",
                    "score_coupled_images",
                )
            },
            "metrics": digest(Path("sewable/eval/metrics.py")),
            "transfer": digest(Path("sewable/eval/sewability.py")),
        },
    )
    data = []
    for i in range(1, 9 if first else n + 1):
        dest = out / f"case_{i:03d}.json"
        if not dest.exists():
            item = {"rank": i, "unseen": unseen[i - 1], "paths": {}}
            cache = {}
            for mode in MODES:
                item[mode] = {}
                for arm in ARMS:
                    raw, prop = sources[arm, mode][i - 1]
                    if not raw["rank"] == prop["rank"] == i:
                        raise ValueError("Inconsistent row")
                    key = compact([raw, prop])
                    if key not in cache:
                        result, trace = score(i, raw, prop, cases[i - 1], keys)
                        label = mode + "_" + arm
                        item["paths"][label] = trace
                        cache[key] = (result, label)
                    value, link = cache[key]
                    item[mode][arm] = value
                    item["paths"][mode + "_" + arm + "_source"] = link
            record_json(dest, json.loads(compact(item)))
        saved = read(dest)
        if saved["rank"] != i or saved["unseen"] != unseen[i - 1]:
            raise ValueError("Wrong resume position")
        saved.pop("paths")
        data.append(saved)
        if i % 20 == 0:
            print(i, flush=True)
    table, effects = summarize(data)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=False)
    write(folder / "summary.csv", table)
    write(folder / "contrasts.csv", effects)
    print("complete", len(data), len(table))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "predictions", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
