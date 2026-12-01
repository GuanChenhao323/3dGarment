"""Replay published sleeve divisions on an unrolled native sewn seam, in material coordinates."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_sewn_sleeve_ease import allocations
from probe_native_notch_registration import coupon, measure


def replay(path):
    for pattern, method, cut, ease, assigned in allocations():
        short, long = float(sum(cut - ease)), float(sum(cut))
        cut_marks = np.cumsum(cut)[:-1]
        observed_marks = np.cumsum(cut - ease)[:-1]
        cases = {method: assigned}
        if method == "two_donors":
            cases["known_divisions"] = ease
            cases["reversed_donors"] = assigned[::-1]
            # Additional oracle information: known front/back subtotals, uniformly distributed within each.
            cases["known_halves"] = np.concatenate(
                [
                    cut[s] * sum(ease[s]) / sum(cut[s])
                    for s in (slice(4), slice(4, None))
                ]
            )
        spec = coupon(short, long - short, "whole")
        path.write_text(json.dumps(spec))
        for arm, estimate in cases.items():
            target_marks = np.cumsum(cut - estimate)[:-1]
            # Both native edges run in the opposite direction from the published divisions.
            marks = [
                [1 - a / short, 1 - b / long]
                for a, b in reversed(list(zip(target_marks, cut_marks, strict=True)))
            ]
            for res in (1.0, 0.5):
                native = measure(
                    path, short, long - short, res, {0: marks}, observed_marks
                )
                mapped = np.asarray(native["mapped_mm"])
                analytic = np.interp(
                    observed_marks,
                    np.r_[0, target_marks, short],
                    np.r_[0, cut_marks, long],
                )
                np.testing.assert_allclose(mapped, analytic, atol=1e-5, rtol=0)
                errors = abs(mapped - cut_marks)
                yield {
                    "pattern": pattern,
                    "method": arm,
                    "resolution_cm": res,
                    "internal_marks": len(errors),
                    "within_3_mm": int(sum(errors <= 3 + 1e-7)),
                    "maximum_mm": max(errors),
                    "mean_mm": np.mean(errors),
                    "assembly_vs_analytic_mm": max(abs(mapped - analytic)),
                }
        path.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with TemporaryDirectory(dir=a.out.parent) as tmp, a.out.open("x", newline="") as f:
        rows = replay(Path(tmp) / "sleeve_specification.json")
        first = next(rows)
        w = csv.DictWriter(f, first)
        w.writeheader()
        w.writerow(first)
        for row in rows:
            w.writerow(row)
            f.flush()
