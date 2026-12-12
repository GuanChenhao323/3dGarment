"""Summarize all archived image outputs. Failures stay in the primary denominator."""

import argparse
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, record_json
from summarize_generated_relations import METHODS, summarize
from summarize_visual_archive import rows
from summarize_visual_mates import interval, write

OUTCOMES = (
    "ok",
    "schema_rejected",
    "missing_reference",
    "generation_rejected",
    "no_match",
)
KEYS = ("t2", "strict", "iou", "f1")


def compare(data, n=453):
    ids = range(1, n + 1)
    sums = summarize(data, ids)
    idx = {(int(r["rank"]), r["arm"]): r for r in data}
    table = []
    for arm in METHODS:
        result = sums[arm]
        row = {"method": arm, **{k: result["status"].get(k, 0) for k in OUTCOMES}}
        row.update(
            {
                k: v
                for k, v in result.items()
                if k not in ("status", "iou", "f1", "cd_mm")
            }
        )
        row.update({k + "_ppm": round(1e6 * result[k]) for k in ("iou", "f1")})
        row["cd_um"] = round(1000 * result["cd_mm"]) if result["cd_n"] else ""
        table.append(row)
    contrasts = []
    for subset in ("all", "common"):
        keys = [
            i
            for i in ids
            if subset == "all" or all(idx[i, m]["status"] == "ok" for m in METHODS)
        ]
        if not keys:
            raise ValueError("No common designs")
        for arm in METHODS:
            if arm == "predicted":
                continue
            d = np.array(
                [
                    [
                        float(idx[i, "predicted"][k]) - float(idx[i, arm][k])
                        for k in KEYS
                    ]
                    for i in keys
                ]
            )
            for metric, delta, (mu, lo, hi) in zip(KEYS, d.T, interval(d), strict=True):
                contrasts.append(
                    {
                        "subset": subset,
                        "control": arm,
                        "metric": metric,
                        "n": len(keys),
                        "higher": int((delta > 0).sum()),
                        "lower": int((delta < 0).sum()),
                        "tied": int((delta == 0).sum()),
                        "ppm": mu,
                        "low_ppm": lo,
                        "high_ppm": hi,
                    }
                )
    return table, contrasts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    totals, deltas = compare(rows(args.csv))
    args.out.mkdir(parents=True, exist_ok=False)
    record_json(
        args.out / "protocol.json",
        {"code": digest(Path(__file__)), "source": digest(args.csv)},
    )
    write(args.out / "summary.csv", totals)
    write(args.out / "contrasts.csv", deltas)
