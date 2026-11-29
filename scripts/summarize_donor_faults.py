"""Summarize paired reference faults and compare shared controls with an earlier run."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from prepare_recovered_drapes import record_json


def summarize(source, parent=None):
    ids = json.loads((source / "protocol.json").read_text())["ids"]
    if parent and json.loads((parent / "protocol.json").read_text())["ids"] != ids:
        raise ValueError("Unmatched fault-test roster")
    subjects = []
    for rid in ids:
        name = hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json"
        row = json.loads((source / name).read_text())
        if row["id"] != rid:
            raise ValueError("Wrong design")
        if parent:
            previous = json.loads((parent / name).read_text())
            for c, old in previous["conditions"].items():
                current = row["conditions"][c]
                if any(current[k] != v for k, v in old.items() if k != "arms") or any(
                    current["arms"][k] != v for k, v in old["arms"].items()
                ):
                    raise ValueError("Repeated controls differ")
        subjects.append(row)
    core = ["target_only", "donor_plus", "donor_minus", "distant_plus"]
    report = {
        "designs": len(ids),
        "has_candidate": sum(bool(r["candidates"]) for r in subjects),
        "groups": {},
    }
    for group, conditions in (
        ("common", core),
        ("sleeve", core + ["sibling_plus", "both_refs_plus"]),
    ):
        cases = [
            r
            for r in subjects
            if all(r["conditions"].get(c, {}).get("target_failed") for c in conditions)
        ]
        if not cases:
            continue
        rows = {}
        draws = np.random.default_rng(0).integers(len(cases), size=(5000, len(cases)))
        for c in conditions:
            trials = [r["conditions"][c] for r in cases]
            arms = {}
            for arm in trials[0]["arms"]:
                values = [t["arms"][arm] for t in trials]
                success = np.array([v["target_pass"] for v in values], dtype=int)
                base = np.array(
                    [t["arms"]["no_donor"]["target_pass"] for t in trials], dtype=int
                )
                arms[arm] = {
                    "restored": int(success.sum()),
                    "preserved": sum(
                        bool(
                            v["target_pass"]
                            and not v["lost"]
                            and not v["untouched_over_1mm"]
                        )
                        for v in values
                    ),
                    "gain_vs_no_donor_ci95_pp": (
                        100
                        * np.quantile(
                            (success - base)[draws].mean(axis=1), [0.025, 0.975]
                        )
                    ).tolist(),
                }
            rows[c] = {
                "donor_failed": sum(t["donor_failed"] for t in trials),
                "routed_as_sparse": sum(t["use_donor"] for t in trials),
                "active": sum(t["active"] for t in trials),
                "arms": arms,
            }
        report["groups"][group] = {"n": len(cases), "conditions": rows}
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--parent", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    record_json(a.out, summarize(a.source, a.parent))
