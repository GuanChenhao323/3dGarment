"""Compare frozen 5,250 and final predictions after the same broad-input correction."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from test_frozen_seam_memory import read_view
from test_seams_after_coordinate_repair import assess, manifests


def compare(root, baseline, out):
    ids, _, paths = manifests(root, None, "broad")
    final, _ = read_view(root / "pert", 500)
    early, predictions = read_view(root / "ckpt5250_pert", 500)
    if any(
        early[k] != final[k]
        for k in ("ids", "revision", "records_sha256", "config_sha256")
    ):
        raise ValueError("Mismatched checkpoint inputs")
    if (Path(early["adapter"]).name, Path(final["adapter"]).name) != (
        "checkpoint-5250",
        "final",
    ):
        raise ValueError("Unexpected checkpoints")
    if early["adapter_sha256"] == final["adapter_sha256"]:
        raise ValueError("Identical checkpoint digests")
    if not (baseline / "aggregate.csv").is_file():
        raise ValueError("Incomplete final-model reference")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    with (
        paths[0].open() as clean,
        paths[1].open() as received,
        (baseline / "cases.jsonl").open() as reference,
    ):
        for rid, pred, stored in zip(ids, predictions, reference, strict=True):
            cr, dr, prev = (
                json.loads(next(clean)),
                json.loads(next(received)),
                json.loads(stored),
            )
            if not rid == cr["id"] == dr["id"] == prev["id"]:
                raise ValueError("Unmatched pattern")
            arms, trace = assess(cr, dr, pred)
            if any(
                arms[k] != prev["arms"][k]
                for k in ("stop", "shape", "equal", "declared")
            ):
                raise ValueError("Nonmodel arms changed")
            a, b = arms["v2"], prev["arms"]["v2"]
            keys = (
                "recovered",
                "recovered_gathers",
                "lost",
                "flagged_intact_gathers",
                "missed_residual_equal",
            )
            row = {k: (a[k], b[k]) for k in keys}
            for k in ("restored", "harmed"):
                old, new = [
                    {pair(*v) for v in t[k]}
                    for t in (trace["v2"], prev["stage_two_changes"]["v2"])
                ]
                row[k + "_exclusive"] = len(old - new), len(new - old)
            rows.append(row)
    draws = np.random.default_rng(20261201).integers(len(ids), size=(2000, len(ids)))
    with (out / "aggregate.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["metric", "checkpoint_5250", "final", "final_minus_5250", "lo95", "hi95"]
        )
        for k in rows[0]:
            values = np.asarray([r[k] for r in rows])
            delta = values[:, 1] - values[:, 0]
            writer.writerow(
                [
                    k,
                    *values.sum(axis=0),
                    delta.sum(),
                    *np.percentile(delta[draws].sum(axis=1), [2.5, 97.5]),
                ]
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "baseline", "out"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    compare(a.root, a.baseline, a.out)
