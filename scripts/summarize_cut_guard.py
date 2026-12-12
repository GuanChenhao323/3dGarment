"""Audit every saved step and estimate paired effects of geometry-aware backtracking."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from replay_cut_guard import FIELDS, MODES
from summarize_visual_archive import rows
from summarize_visual_mates import interval, write

METRICS = (
    "t1_fail",
    "introduced",
    "new_issue",
    "directed",
    "cut_directed",
    "exact_cut_directed",
    "over",
    "fixed",
    "harmed",
    "iou",
    "f1",
)
PAIRS = (
    ("global_guard", "original"),
    ("local_guard", "original"),
    ("local_guard", "global_guard"),
)


def validate(row, base, mode, trace):
    if (
        row["status"] != base["status"]
        or row["method"] != mode
        or row["rank"] != base["rank"]
    ):
        raise ValueError("Lost design")
    if mode != "original" and (row["introduced"] or row["new_issue"]):
        raise ValueError("New cut issue")
    if mode == "original" and any(
        row[k] != base[k]
        for k in (
            "directed",
            "over",
            "fixed",
            "harmed",
            "iou",
            "f1",
            "cd_mm",
            "t1_fail",
        )
    ):
        raise ValueError("Original mismatch")
    if not row["valid"]:
        if row["status"] in ("ok", "no_match") or any(row[k] for k in FIELDS):
            raise ValueError("Scored rejection")
        return
    if (
        row["complete"] != base["complete"]
        or row["matched"] != base["matched"]
        or row["motion_um"] > 10000
    ):
        raise ValueError("Correspondence or motion mismatch")
    if row["before"] - row["fixed"] + row["harmed"] != row["over"] or row[
        "over"
    ] != len(trace[mode]["bad"]):
        raise ValueError("Invalid seam accounting")
    if (
        row["directed"] != int(row["complete"] and not row["over"])
        or row["cut_directed"] != row["directed"] * (1 - row["t1_fail"])
        or row["exact_cut_directed"] != row["cut_directed"] * base["exact"]
    ):
        raise ValueError("Invalid verdict")


def run(scores, guard, out, pilot):
    cfg = read(guard / "protocol.json")
    if cfg["source"] != digest(scores / "protocol.json") or cfg["pilot"] != pilot:
        raise ValueError("Wrong study")
    n = 32 if pilot else 500
    data = rows(guard / "scores.csv")
    if [(int(r["rank"]), r["method"]) for r in data] != [
        (i, m) for i in range(1, n + 1) for m in MODES
    ]:
        raise ValueError("Unpaired results")
    by = {}
    added = Counter()
    for i in range(1, n + 1):
        path = scores / f"case_{i:03d}.json"
        ref = read(path)
        base = next(r for r in ref["rows"] if r["method"] == "visual_program")
        rec = read(guard / path.name)
        if rec["source"] != digest(path):
            raise ValueError("Mixed runs")
        for j, (m, r) in enumerate(zip(MODES, rec["rows"], strict=True)):
            validate(r, base, m, rec["trace"])
            if {k: str(v) if v is not None else "" for k, v in r.items()} != data[
                (i - 1) * len(MODES) + j
            ]:
                raise ValueError("Trace mismatch")
            by[i, m] = r
        if rec["trace"]:
            added.update({x[1] for x in rec["trace"]["original"]["added"]})
    totals = []
    for m in MODES:
        group = [by[i, m] for i in range(1, n + 1)]
        cds = [r["cd_mm"] for r in group if r["cd_mm"] is not None]
        totals.append(
            {
                "method": m,
                "n": n,
                **{
                    k: sum(r[k] for r in group)
                    for k in FIELDS
                    if k not in ("motion_um", "iou", "f1", "cd_mm")
                },
                "max_um": max(r["motion_um"] for r in group),
                **{
                    k + "_ppm": round(1e6 * np.mean([r[k] for r in group]))
                    for k in ("iou", "f1")
                },
                "cd_n": len(cds),
                "cd_um": round(1000 * np.mean(cds)) if cds else 0,
            }
        )
    contrasts = []
    cols = [(a, b, k) for a, b in PAIRS for k in METRICS]
    delta = np.array(
        [[by[i, a][k] - by[i, b][k] for a, b, k in cols] for i in range(1, n + 1)]
    )
    for (a, b, k), d, (mean, lo, hi) in zip(
        cols, delta.T, interval(delta), strict=True
    ):
        contrasts.append(
            {
                "method": a,
                "baseline": b,
                "metric": k,
                "n": n,
                "positive": int((d > 0).sum()),
                "negative": int((d < 0).sum()),
                "delta_ppm": mean,
                "lo_ppm": lo,
                "hi_ppm": hi,
            }
        )
    out.mkdir(exist_ok=False, parents=True)
    write(out / "summary.csv", totals)
    write(out / "contrasts.csv", contrasts)
    record_json(
        out / "protocol.json",
        {
            "script": digest(Path(__file__)),
            "scores": digest(guard / "scores.csv"),
            "new_failure_designs": dict(added),
            "draws": 10000,
            "seed": 1212,
        },
    )
    print("complete", len(data), added)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("scores", "guard", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
