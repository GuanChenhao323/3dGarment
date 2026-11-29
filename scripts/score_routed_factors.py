"""Score the frozen outline correction and both routing rules on identical sleeve segments."""

import argparse
import json
from pathlib import Path

import numpy as np
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json


def run(a):
    factors = json.loads(a.factors.read_text())
    route = json.loads((a.route / "gates.json").read_text())
    cal = json.loads((a.route / "calibration.json").read_text())
    if factors["model"] != cal["model"] or route["calibration"] != digest(
        a.route / "calibration.json"
    ):
        raise ValueError("Different trained models or routes")
    gates = {(r["id"], r["view"]): r["gate"] for r in route["rows"]}
    summary = {}
    for v in ("clean", "sparse", "broad"):
        rows = [r for r in factors["rows"] if r["view"] == v]
        if len(rows) != 1768:
            raise ValueError("Incomplete segment roster")
        for scope in ("all", "available", "asymmetric", "symmetric"):
            sub = [
                r
                for r in rows
                if scope == "all"
                or (scope == "available" and r["available"])
                or (scope == "asymmetric" and r["asymmetry"])
                or (scope == "symmetric" and not r["asymmetry"])
            ]
            cases = {}
            passed = {}
            for r in sub:
                estimates = dict(r["estimate"])
                g = gates[r["id"], v]
                for name, cut in cal["cutoffs"].items():
                    estimates[name] = estimates[
                        "outline" if g[name] > cut else "mixture"
                    ]
                flags = {
                    k: int(abs(r["short"] * r["factor"] / value - r["short"]) <= 3)
                    for k, value in estimates.items()
                }
                for k, flag in flags.items():
                    stats = passed.setdefault(k, [0, 0, 0, 0])
                    stats[0] += flag
                    stats[1] += flag * int(r["broken"])
                    stats[2] += int(flag > flags["mixture"])
                    stats[3] += int(flag < flags["mixture"])
                    cases.setdefault(r["id"], {}).setdefault(k, []).append(flag)
            out = {}
            for n in passed:
                delta = np.array(
                    [np.mean(c[n]) - np.mean(c["mixture"]) for c in cases.values()]
                )
                draws = np.random.default_rng(323).integers(
                    len(delta), size=(4000, len(delta))
                )
                out[n] = {
                    "passes": passed[n][0],
                    "broken_passes": passed[n][1],
                    "paired_gains": passed[n][2],
                    "paired_losses": passed[n][3],
                    "difference_ci95_pp": (
                        100 * np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
                    ).tolist(),
                }
            summary[v + "_" + scope] = {
                "segments": len(sub),
                "designs": len(cases),
                "broken": sum(r["broken"] for r in sub),
                "arms": out,
            }
    record_json(
        a.out,
        {
            "factors": digest(a.factors),
            "route": digest(a.route / "gates.json"),
            "summary": summary,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("factors", "route", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
