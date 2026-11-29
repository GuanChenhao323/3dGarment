"""Require each repaired damaged draft's clean twin to retain its original shape and seams."""

import argparse
import json
from pathlib import Path

import numpy as np

from prepare_recovered_drapes import record_json


def read_run(directory):
    n = json.loads((directory / "summary.json").read_text())["n"]
    rows = {}
    for path in directory.glob("*.json"):
        if path.stem in ("summary", "protocol"):
            continue
        row = json.loads(path.read_text())
        if row["id"] in rows:
            raise ValueError("Duplicate draft")
        rows[row["id"]] = row
    if len(rows) != n:
        raise ValueError("Incomplete run")
    return rows


def score(clean_run, damage_run, reference, candidates=()):
    clean, damage = read_run(clean_run), read_run(damage_run)
    if clean.keys() != damage.keys() or not clean:
        raise ValueError("Clean and damaged rosters differ")
    cp, dp = (
        json.loads((d / "protocol.json").read_text()) for d in (clean_run, damage_run)
    )
    if (
        cp["damage"] != cp["clean"]
        or set(cp["ids"]) != clean.keys()
        or cp.get("calibration") != dp.get("calibration")
        or any(cp[k] != dp[k] for k in ("clean", "weights", "source", "ids"))
    ):
        raise ValueError("Clean geometry or repair methods differ")
    ids = sorted(clean)
    if len({clean[i]["design"] for i in ids}) != len(ids):
        raise ValueError("Expected independent designs")
    arms = set(clean[ids[0]]["arms"])
    totals = {arm: [] for arm in arms}
    if len(set(candidates)) != len(candidates) or set(candidates) - arms:
        raise ValueError("Candidate ceiling names missing or duplicated")
    if any(a in {"program", "scaled_program", "shuffle"} for a in candidates):
        raise ValueError("Candidate ceiling requires deployable arms")
    coverage = {"targets": [], "safe_on_damaged": [], "safe_on_both": []}
    eligible = []
    for i in ids:
        c, d = clean[i], damage[i]
        if (
            c["design"] != d["design"]
            or c["unchanged_points"] != c["points"]
            or any(c["broken"].values())
            or c["points"] != d["points"]
            or c["arms"].keys() != arms
            or d["arms"].keys() != arms
        ):
            raise ValueError("Inconsistent design twins or arms")
        eligible.append([d["broken"][k] > 0 for k in ("seam_equal", "gather")])
        attainable = {key: np.zeros(3, dtype=bool) for key in coverage}
        for arm in arms:
            clean_arm, dam_arm = c["arms"][arm], d["arms"][arm]
            retained = clean_arm["lost"] == 0 and clean_arm["untouched_over_1mm"] == 0
            local = dam_arm["lost"] == 0 and dam_arm["untouched_over_1mm"] == 0
            recovered = [
                d["broken"][k] > 0 and dam_arm["recovered"][k] == d["broken"][k]
                for k in ("seam_equal", "gather")
            ]
            target = np.array([*recovered, all(recovered)])
            safe = target & local
            both = safe & retained
            totals[arm].append([retained, *both])
            if arm in candidates:
                for key, passes in zip(coverage, (target, safe, both), strict=True):
                    attainable[key] |= passes
        for key in coverage:
            coverage[key].append(attainable[key])
    eligible = np.array(eligible)
    groups = [np.ones(len(ids), dtype=bool), *eligible.T, eligible.all(axis=1)]
    summary = {}
    rng = np.random.default_rng(0)
    for j, (name, subset) in enumerate(
        zip(("clean_intact", "ordinary", "gather", "both"), groups, strict=True)
    ):
        n = int(subset.sum())
        if not n:
            summary[name] = {"eligible": 0, "arms": {}}
            continue
        ref = np.array(totals[reference], dtype=int)[subset, j]
        draws = rng.integers(n, size=(5000, n))
        arms_out = {}
        for arm in sorted(arms):
            v = np.array(totals[arm], dtype=int)[subset, j]
            diff = v - ref
            arms_out[arm] = {
                "pass": int(v.sum()),
                "gains": int((diff > 0).sum()),
                "losses": int((diff < 0).sum()),
                "delta_ci95_pp": (
                    100 * np.quantile(diff[draws].mean(axis=1), [0.025, 0.975])
                ).tolist(),
            }
        summary[name] = {"eligible": n, "arms": arms_out}
    result = {"reference": reference, "summary": summary}
    if candidates:
        result["candidates"] = list(candidates)
        result["oracle_any_one_candidate"] = {
            key: dict(
                zip(
                    ("ordinary", "gather", "both"),
                    np.sum(values, axis=0).tolist(),
                    strict=True,
                )
            )
            for key, values in coverage.items()
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--damaged", type=Path, required=True)
    parser.add_argument("--reference", default="named_edges")
    parser.add_argument("--candidates", nargs="+", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    record_json(
        args.out, score(args.clean, args.damaged, args.reference, args.candidates)
    )
