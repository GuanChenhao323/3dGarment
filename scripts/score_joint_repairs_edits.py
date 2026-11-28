"""Score repair, edit propagation and their intersection on identical eligible garments."""

import argparse
from itertools import islice
import json
from pathlib import Path

import numpy as np

from compare_visible_repairs import pair


def by_id(path):
    with path.open() as f:
        rows = list(map(json.loads, f))
    index = {r["id"]: r for r in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate ID in {path}")
    return index


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "edits", "repair-dir", "out"):
        ap.add_argument("--" + name, required=True, type=Path)
    args = ap.parse_args()
    with args.records.open() as stream:
        rows = list(map(json.loads, islice(stream, 500)))
    ids = [r["id"] for r in rows]
    if len(set(ids)) != 500:
        raise ValueError("Expected 500 distinct validation IDs")
    eligible = []
    for r in rows:
        stitches = {pair(*s[:2]) for s in json.loads(r["geometry_text"])["stitches"]}
        target = json.loads(r["messages"][-1]["content"][0]["text"])
        if any(c[0] == "gather" and pair(*c[1:3]) in stitches for c in target["constraints"]):
            eligible.append(r["id"])
    edits = by_id(args.edits)
    if list(edits) != eligible:
        raise ValueError("Incomplete edit cohort or changed file order")
    rng = np.random.default_rng(0)
    draws = rng.integers(len(eligible), size=(5000, len(eligible)))
    summary = {"eligible": len(eligible), "all": len(ids), "arms": {}, "model_minus_control": {}}
    outcomes = {}
    for label in ("model", "length", "equal"):
        repairs = by_id(args.repair_dir / f"sparse_{label}.jsonl")
        if list(repairs) != ids:
            raise ValueError(f"Incomplete {label} repair arm or changed order")
        repair = np.array([repairs[gid]["joint"] for gid in eligible])
        edit = np.array([edits[gid]["arms"]["full_" + label]["propagated"] for gid in eligible])
        events = {"repair": repair, "edit": edit, "both": repair & edit}
        outcomes[label] = events
        summary["arms"][label] = {
            **{k: int(v.sum()) for k, v in events.items()},
            "repair_all500": sum(r["joint"] for r in repairs.values()),
        }
    for label in ("length", "equal"):
        paired = {}
        for metric in ("repair", "edit", "both"):
            delta = outcomes["model"][metric].astype(int) - outcomes[label][metric]
            paired[metric] = {
                "model_only": int((delta == 1).sum()),
                "control_only": int((delta == -1).sum()),
                "difference_pp": float(100 * delta.mean()),
                "paired_95ci_pp": (100 * np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])).tolist(),
            }
        summary["model_minus_control"][label] = paired
    with args.out.open("x") as out:
        json.dump(summary, out, indent=2)


if __name__ == "__main__":
    main()
