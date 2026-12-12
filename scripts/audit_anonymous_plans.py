"""Separate producing a new cyclic graph from recovering the right new graph."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_stitch_novelty import LEVELS, index, records
from predict_stitch_program import digest, read, record_json
from stitch_topology import structure
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import ARMS
from sewable.gen.train import target_of

MODES = ("unmasked", "legal")
METRICS = ("valid", "panel_count", "stitch_count", "panels", "runs", "exact", "novel")
CONDITIONS = [(a, m) for a in ARMS for m in MODES]


def compare(data):
    groups = []
    contrasts = []
    for subset in ("total", "seen", "unseen"):
        items = [
            x
            for x in data
            if subset == "total" or x["unseen"] == int(subset == "unseen")
        ]
        if not items:
            continue
        n = len(items)
        mat = {}
        for arm, mode in CONDITIONS:
            scores = [x[arm][mode] for x in items]
            for r in scores:
                if not 0 <= r["exact"] <= r["runs"] <= r["panels"] <= r["valid"] <= 1:
                    raise ValueError("Broken structural comparison")
                if r["exact"] and r["novel"] != r["unseen"]:
                    raise ValueError("Unexpected training coverage")
            mat[arm, mode] = np.array([[x[k] for k in METRICS] for x in scores])
            groups.append(
                {
                    "support": subset,
                    "arm": arm,
                    "mode": mode,
                    "n": n,
                    **{k: sum(r[k] for r in scores) for k in METRICS},
                    "novel_correct": sum(x["exact"] * x["novel"] for x in scores),
                    "unique_graphs": len({x["key"] for x in scores if x["valid"]}),
                }
            )
        pairs = [(("program", m), ("geometry", m)) for m in MODES] + [
            ((a, "legal"), (a, "unmasked")) for a in ARMS
        ]
        for (a, m), (b, k) in pairs:
            d = mat[a, m] - mat[b, k]
            for name, col, (avg, lo, hi) in zip(METRICS, d.T, interval(d), strict=True):
                contrasts.append(
                    {
                        "support": subset,
                        "arm": a,
                        "mode": m,
                        "control": b,
                        "baseline": k,
                        "metric": name,
                        "n": n,
                        "higher": int((col > 0).sum()),
                        "lower": int((col < 0).sum()),
                        "tied": int((col == 0).sum()),
                        "ppm": avg,
                        "lo_ppm": lo,
                        "hi_ppm": hi,
                    }
                )
    return groups, contrasts


def run(paired, predictions, out):
    cfg = read(predictions / "protocol.json")
    m = read(paired / "paired.json")
    if (
        cfg["pilot"]
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["code"] != digest(Path(__file__).with_name("predict_anonymous.py"))
        or any(
            m[k]["geometry"]["sha256"] != digest(paired / f"geometry.{k}.jsonl")
            for k in ("train", "val")
        )
        or any(digest(predictions / k) != v for k, v in cfg["files"].items())
    ):
        raise ValueError("Wrong development inputs")
    lut, ids = index(paired / "geometry.train.jsonl")
    cases = list(records(paired / "geometry.val.jsonl"))
    if (
        len(ids) != 10000
        or len(cases) != 500
        or len({c["design_id"] for c in cases} - ids) != 500
    ):
        raise ValueError("Design split changed")
    generated = {(a, k): read(predictions / a / k / "draw.json") for a, k in CONDITIONS}
    if any(len(v) != 500 for v in generated.values()):
        raise ValueError("Missing proposal")
    data = []
    key_ids = {}
    for i, case in enumerate(cases, 1):
        if case["split"] != "val":
            raise ValueError("Invalid split")
        gt = structure(json.loads(target_of(case)))
        target = lut.keys(gt)
        unseen = 1 - lut.seen(target)[-1]
        row = {"rank": i, "unseen": unseen}
        for a, k in CONDITIONS:
            src = generated[a, k][i - 1]
            if src["rank"] != i or src["status"] not in (
                "ok",
                "limit",
                "illegal",
                "generation_rejected",
            ):
                raise ValueError("Changed generation")
            r = {**dict.fromkeys(METRICS, 0), "unseen": unseen, "key": None}
            if src["status"] == "ok":
                pred = structure(src["geometry"])
                keys = lut.keys(pred)
                r.update(
                    valid=1,
                    panel_count=int(len(pred[0]) == len(gt[0])),
                    stitch_count=int(len(pred[1]) == len(gt[1])),
                    novel=1 - lut.seen(keys)[-1],
                    key=key_ids.setdefault(keys[-1], len(key_ids)),
                )
                r.update(
                    {
                        name: int(val == truth)
                        for name, val, truth in zip(LEVELS, keys, target, strict=True)
                    }
                )
            row.setdefault(a, {})[k] = r
        data.append(row)
    if sum(x["unseen"] for x in data) != 111:
        raise ValueError("Wrong cohort")
    table, contrasts = compare(data)
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "input": digest(predictions / "protocol.json"),
            "topology": digest(Path(__file__).with_name("stitch_topology.py")),
        },
    )
    record_json(out / "details.json", data)
    write(out / "summary.csv", table)
    write(out / "contrasts.csv", contrasts)
    print("complete", len(table), len(contrasts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "predictions", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
