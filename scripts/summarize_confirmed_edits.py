"""Count both requested edits on a fixed confirmation roster, retaining missing or failed solves."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from prepare_recovered_drapes import record_json


def edit_outcome(trials):
    if len(trials) != 2:
        return "incomplete"
    for key in ("accepted", "target", "program"):
        if not all(t[key] for t in trials):
            return key
    return "passed"


def summarize(folder):
    meta = json.loads((folder / "protocol.json").read_text())
    rows = []
    for rid in meta["ids"]:
        r = json.loads(
            (
                folder / (hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json")
            ).read_text()
        )
        if r["id"] != rid:
            raise ValueError("Different confirmation garment")
        rows.append(r)
    eligible = [r for r in rows if r["eligible_gathers"]]
    summary = {
        "designs": len(rows),
        "eligible": len(eligible),
        "failed_records": sum("failure" in r for r in eligible),
        "strata": {},
    }
    for name, subset in (
        ("all", eligible),
        ("target_update", [r for r in eligible if r.get("target_update")]),
        ("cap_group", [r for r in eligible if r.get("group_updates", 0) > 1]),
    ):
        if not subset:
            continue
        values = {}
        stages = {}
        for arm in [*meta["arms"], "supported_group_only"]:
            stages[arm] = []
            for row in subset:
                selected = arm
                if arm == "supported_group_only":
                    selected = (
                        "mirrored_sleeve_cap"
                        if row.get("group_updates", 0) > 1
                        else "original"
                    )
                stages[arm].append(edit_outcome(row["arms"].get(selected, [])))
            values[arm] = np.array([s == "passed" for s in stages[arm]], dtype=int)
        draws = np.random.default_rng(0).integers(len(subset), size=(5000, len(subset)))
        outcomes = {}
        for arm, v in values.items():
            diff = v - values["original"]
            outcomes[arm] = {
                "both": int(v.sum()),
                "gained": int((diff > 0).sum()),
                "lost": int((diff < 0).sum()),
                "first_unmet_check": dict(Counter(stages[arm])),
                "lost_at": dict(Counter(s for s, d in zip(stages[arm], diff) if d < 0)),
                "gained_from": dict(
                    Counter(s for s, d in zip(stages["original"], diff) if d > 0)
                ),
                "difference_ci95_pp": (
                    100 * np.quantile(diff[draws].mean(axis=1), [0.025, 0.975])
                ).tolist(),
            }
        summary["strata"][name] = {"n": len(subset), "arms": outcomes}
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    record_json(a.out, summarize(a.run))
