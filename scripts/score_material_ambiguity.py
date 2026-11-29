"""Measure conditional correspondence ambiguity on program-declared gathers."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from calibrate_seam_residuals import lengths, relations, residual
from evaluate_contextual_seam_lengths import selected_rows
from prepare_recovered_drapes import record_json


def score(clean, results):
    roster = set()
    for f in results.glob("*.json"):
        if f.stem in {"summary", "protocol"}:
            continue
        rid = json.loads(f.read_text())["id"]
        if f.stem != hashlib.sha256(rid.encode()).hexdigest()[:16]:
            raise ValueError(f"Unexpected result identifier in {f.name}")
        roster.add(rid)
    if len(roster) != json.loads((results / "summary.json").read_text())["n"]:
        raise ValueError("Incomplete repair roster")
    counts = Counter()
    rows = []
    for rid, r in selected_rows(clean, None, roster).items():
        target = r["messages"][-1]["content"][0]["text"]
        if any(c[0] == "notch_pair" for c in json.loads(target)["constraints"]):
            raise ValueError("This analysis assumes an endpoint-only program")
        observed = lengths(r)
        for key, declarations in relations(target).items():
            for c in declarations:
                if c[0] != "gather":
                    continue
                counts["declared"] += 1
                _, error = residual(key, observed[key], c)
                if abs(error) > 3:
                    counts["outside_3mm_program_tolerance"] += 1
                    continue
                i = int(tuple(c[1]) == key[1])
                long, short = observed[key][i], observed[key][1 - i]
                if not (0 < short <= long <= 2 * short):
                    counts["outside_feed_bounds"] += 1
                    continue
                # Both extrema are attained by putting all 2:1 feed first or last.
                width = min(long - short, 2 * short - long)
                rows.append(
                    dict(
                        id=rid,
                        edges=c[1:3],
                        short_mm=short,
                        long_mm=long,
                        maximum_width_mm=width,
                    )
                )
    widths = np.array([r["maximum_width_mm"] for r in rows])
    return {
        "designs": len(roster),
        "counts": dict(counts),
        "eligible": len(rows),
        "eligible_designs": len({r["id"] for r in rows}),
        "width_quantiles_mm": dict(
            zip(["q25", "q50", "q75"], np.quantile(widths, [0.25, 0.5, 0.75]))
        ),
        "above_10mm": int((widths > 10).sum()),
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    a = parser.parse_args()
    record_json(a.out, score(a.clean, a.results))
