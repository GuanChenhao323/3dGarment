"""Summarize oracle displacement experiments on the entire registered repair cohort."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from prepare_recovered_drapes import record_json


def summarize(root):
    protocol = json.loads((root / "protocol.json").read_text())
    rows = []
    for rid in protocol["ids"]:
        record = json.loads(
            (
                root / (hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json")
            ).read_text()
        )
        if record["id"] != rid:
            raise ValueError("Displacement record mismatch")
        rows.append(record)
    arms = {}
    for arm in rows[0]["arms"]:
        vals = [r["arms"][arm] for r in rows]
        target = [
            all(r["broken"].values()) and r["broken"] == v["recovered"]
            for r, v in zip(rows, vals, strict=True)
        ]
        valid = [v["lost"] == 0 and v["untouched_over_1mm"] == 0 for v in vals]
        arms[arm] = {
            "boundary_mm": float(np.mean([v["mae"] for v in vals])),
            "recovered_gather": sum(v["recovered"]["gather"] for v in vals),
            "recovered_ordinary": sum(v["recovered"]["seam_equal"] for v in vals),
            "previously_valid_lost": sum(v["lost"] for v in vals),
            "both_targets": sum(target),
            "both_with_preservation": sum(
                t and z for t, z in zip(target, valid, strict=True)
            ),
            "fallbacks": sum(v["fallback"] for v in vals),
        }
    return {
        "n": len(rows),
        "both_eligible": sum(all(r["broken"].values()) for r in rows),
        "broken": {k: sum(r["broken"][k] for r in rows) for k in rows[0]["broken"]},
        "arms": arms,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    record_json(a.out, summarize(a.run))
