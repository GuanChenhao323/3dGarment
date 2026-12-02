"""Measure simulation-repeat and material-station sensitivity without tuning on the release."""

import argparse
import csv
from pathlib import Path
from statistics import mean

from compare_sleeve_width_profiles import SITES
from edit_matched_cap_intents import read
from test_full_range_sleeve_profile import project


def run(root, output):
    protocol = read(root / "protocol.json")
    scores = {r["method"]: r for r in read(root / "scores.json")}
    truth = scores["three"]["truth"]
    nodes, flat, reading = (protocol[k] for k in ("nodes", "flat", "readings_mm"))
    shifts = {
        q: [read(root / f"r{q:.2f}" / str(i) / "profile.json")["shift"] for i in (0, 1)]
        for q in (1.0, 1.2, 2.0)
    }
    rows = []
    for repeat in ("pooled", "0", "1"):
        off = {
            q: [mean(v) for v in zip(*both, strict=True)]
            if repeat == "pooled"
            else both[int(repeat)]
            for q, both in shifts.items()
        }
        for method in ("two", "three"):
            refs = []
            for q, base in zip(nodes, flat, strict=True):
                lo, hi = (1.2, 2.0) if method == "three" and q > 1.2 else (1.0, 1.2)
                mix = (q - lo) / (hi - lo)
                refs.append(
                    [
                        x + (1 - mix) * u + mix * v
                        for x, u, v in zip(base, off[lo], off[hi], strict=True)
                    ]
                )
            for omitted in [None, *range(len(SITES))]:
                keep = [j for j in range(len(SITES)) if j != omitted]
                pred = project(
                    [reading[j] for j in keep],
                    nodes,
                    [[z[j] for j in keep] for z in refs],
                )
                if (
                    repeat == "pooled"
                    and omitted is None
                    and (pred is None or abs(pred - scores[method]["choice"]) > 1e-8)
                ):
                    raise ValueError("Primary calibration failed replay")
                rows.append(
                    dict(
                        repeat=repeat,
                        method=method,
                        omitted="none" if omitted is None else SITES[omitted],
                        estimate=pred,
                        signed_error=None if pred is None else pred - truth,
                    )
                )
    with output.open("x", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
