"""Count named-label support and paired graph recovery after training equality restrictions."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from fit_image_incidence import factors
from predict_stitch_program import digest, read, record_json
from score_image_incidence import KEYS, LEVELS
from summarize_visual_archive import rows
from summarize_visual_mates import interval, write
from tie_image_incidence import encode_graph, equalities, obeys

from sewable.gen.train import target_of


def run(paired, fit, original, scores, restricted, out):
    cfg = read(fit / "protocol.json")
    plans = read(original / "graphs.json")
    val = paired / "geometry.val.jsonl"
    train = fit / "inventory.npy"
    if (
        cfg["pilot"]
        or digest(paired / "paired.json") != cfg["paired"]
        or digest(val) != read(paired / "paired.json")["val"]["geometry"]["sha256"]
        or digest(train) != cfg["files"]["inventory.npy"]
        or digest(original / "graphs.json")
        != read(original / "protocol.json")["graphs"]
        or digest(original / "protocol.json")
        != read(restricted / "all" / "protocol.json")["source"]
    ):
        raise ValueError("Mismatched evaluation")
    lut = {tuple(k): j for j, k in enumerate(cfg["vocabulary"])}
    tie = equalities(np.load(train, allow_pickle=False))

    def table(pred, path):
        info = read(path / "protocol.json")
        if info["plans"] != digest(pred / "protocol.json") or info["rows"] != digest(
            path / "rows.csv"
        ):
            raise ValueError("Missing trace")
        return [r for r in rows(path / "rows.csv") if r["method"] == "joint"]

    old = table(original, scores)
    new = table(restricted / "all", restricted / "grade")
    data = []
    for i, (r, g, a, b) in enumerate(
        zip(records(val), plans, old, new, strict=True), 1
    ):
        if (
            [int(k["rank"]) for k in (g, a, b)] != [i] * 3
            or a["unseen"] != b["unseen"]
            or a["target"] != b["target"]
        ):
            raise ValueError("Different ranks")
        target = factors(json.loads(target_of(r)))
        allowed = all(k in lut for k in target) and obeys([lut[k] for k in target], tie)
        invalid = int(not obeys(encode_graph(g["joint"], lut), tie))
        if not invalid and a != b:
            raise ValueError("Already feasible optimum changed")
        data.append(
            {
                "unseen": int(a["unseen"]),
                "available": int(allowed),
                "excluded": invalid,
                "lost_candidate": invalid * int(a["exact"]),
                "source": a,
                "result": b,
            }
        )
    if len(data) != 500:
        raise ValueError("Wrong cohort")
    totals = []
    contrasts = []
    for label in ("total", "seen", "unseen"):
        part = [
            r for r in data if label == "total" or r["unseen"] == int(label == "unseen")
        ]
        totals.append(
            {
                "support": label,
                "method": "tied",
                "n": len(part),
                **{k: sum(int(r["result"][k]) for r in part) for k in KEYS},
                **{
                    k: sum(r[k] for r in part)
                    for k in ("available", "excluded", "lost_candidate")
                },
            }
        )
        metrics = (*LEVELS, "roster")
        delta = np.array(
            [[int(r["result"][k]) - int(r["source"][k]) for k in metrics] for r in part]
        )
        for k, v, (m, lo, hi) in zip(metrics, delta.T, interval(delta), strict=True):
            contrasts.append(
                {
                    "support": label,
                    "baseline": "joint",
                    "metric": k,
                    "n": len(part),
                    "gain": int((v > 0).sum()),
                    "loss": int((v < 0).sum()),
                    "delta_ppm": m,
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
            "source": digest(scores / "rows.csv"),
            "restricted": digest(restricted / "grade/rows.csv"),
            "code": digest(Path(__file__)),
            "seed": 1212,
            "draws": 10000,
        },
    )
    print("checked", len(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "fit", "original", "scores", "restricted", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
