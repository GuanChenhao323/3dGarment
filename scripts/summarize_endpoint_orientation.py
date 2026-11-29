"""Compare start- and end-fault twins on exactly the same failed targets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from prepare_recovered_drapes import record_json


def summarize(folder, gated_arms=()):
    ids = json.loads((folder / "protocol.json").read_text())["ids"]
    subjects = []
    for rid in ids:
        r = json.loads(
            (
                folder / (hashlib.sha256(rid.encode()).hexdigest()[:16] + ".json")
            ).read_text()
        )
        if r["id"] != rid:
            raise ValueError("Unexpected orientation result")
        if gated_arms:
            for row in r["rows"]:
                if "skip" in row:
                    continue
                for arm in gated_arms:
                    row["arms"]["active_" + arm] = row["arms"][
                        arm if row["active"] else "old"
                    ]
        subjects.append(r)
    out = {}
    clean_rows = {}
    if gated_arms:
        for r in subjects:
            (clean,) = [row for row in r["rows"] if row["kind"] == "clean"]
            clean_rows[r["id"]] = {
                arm: v["lost"] == 0 and v["untouched"] == 0
                for arm, v in clean["arms"].items()
            }
    for kind in ("seam_equal", "gather"):
        eligible = []
        outcomes = {}
        counts = {
            "selected": 0,
            "both_failed": 0,
            "start_only_failed": 0,
            "end_only_failed": 0,
            "neither_failed": 0,
            "skipped": 0,
        }
        for s in subjects:
            twin = {r["tip"]: r for r in s["rows"] if r["kind"] == kind}
            if not twin:
                continue
            counts["selected"] += 1
            if set(twin) != {"start", "end"}:
                raise ValueError("Incomplete orientation pair")
            if any("skip" in r for r in twin.values()):
                counts["skipped"] += 1
                continue
            if (
                twin["start"]["pair"] != twin["end"]["pair"]
                or twin["start"]["side"] != twin["end"]["side"]
            ):
                raise ValueError("Targets differ across endpoint intervention")
            a, b = twin["start"]["failed"], twin["end"]["failed"]
            key = (
                "both_failed"
                if a and b
                else (
                    "start_only_failed"
                    if a
                    else "end_only_failed" if b else "neither_failed"
                )
            )
            counts[key] += 1
            if a and b:
                if gated_arms:
                    twin["clean_pass"] = clean_rows[s["id"]]
                eligible.append(twin)
        if eligible:
            for arm in eligible[0]["start"]["arms"]:
                by_tip = {}
                for tip in ("start", "end"):
                    values = [t[tip]["arms"][arm] for t in eligible]
                    passed = np.array([v["passed"] for v in values])
                    safe = passed & np.array(
                        [v["lost"] == 0 and v["untouched"] == 0 for v in values]
                    )
                    by_tip[tip] = {
                        "pass": int(passed.sum()),
                        "preserved_pass": int(safe.sum()),
                        "boundary_mm": float(np.mean([v["mae"] for v in values])),
                    }
                    if gated_arms:
                        by_tip[tip]["preserved_with_clean_twin"] = int(
                            np.sum(safe & [t["clean_pass"][arm] for t in eligible])
                        )
                flags = np.array(
                    [
                        [t[tip]["arms"][arm]["passed"] for tip in ("start", "end")]
                        for t in eligible
                    ],
                    dtype=int,
                )
                delta = flags[:, 1] - flags[:, 0]
                draws = np.random.default_rng(0).integers(
                    len(delta), size=(5000, len(delta))
                )
                outcomes[arm] = {
                    **by_tip,
                    "start_only": int((delta < 0).sum()),
                    "end_only": int((delta > 0).sum()),
                    "end_minus_start_ci95_pp": (
                        100 * np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
                    ).tolist(),
                }
        out[kind] = {**counts, "arms": outcomes}
    summary = {"designs": len(ids), "conditions": out}
    if gated_arms:
        summary["clean_retained"] = {
            arm: sum(row[arm] for row in clean_rows.values())
            for arm in next(iter(clean_rows.values()))
        }
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gated-arms", nargs="+", default=[])
    a = p.parse_args()
    record_json(a.out, summarize(a.run, a.gated_arms))
