"""Calibrate the prospective repair policy on measured garment-level harm."""

import argparse
import json
from pathlib import Path

from calibrate_sleeve_repair_harm import select_policy
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json


def read_run(folder, cohort, expected):
    protocol = json.loads((folder / "protocol.json").read_text())
    if protocol["cohort"] != cohort or protocol["limit"] or protocol["roster"]:
        raise ValueError("Expected a full registered cohort")
    ids = set()
    views = {"clean", "sparse", "broad"}
    for view in views:
        current = {p.name.rsplit("_", 1)[0] for p in folder.glob(f"rand*_{view}.json")}
        if len(current) != expected or (ids and ids != current):
            raise ValueError("Incomplete or unmatched cohorts")
        ids = current
    summary = json.loads((folder / "summary.json").read_text())
    if any(s["designs"] != expected for s in summary.values()):
        raise ValueError("Bad summary denominator")
    return protocol, summary, ids


def run(calibration, out, test):
    protocol, stats, cal_ids = read_run(calibration, "calibration", 175)
    grid = {
        f"{model}_{budget}": (model, -budget)
        for model in ("risk", "independent_risk")
        for budget in protocol["budgets"]
    }
    # A tie goes to the lower prospective risk budget.
    selected = select_policy(stats, grid)
    out.mkdir(exist_ok=True, parents=True)
    frozen = out / "calibration.json"
    record_json(
        frozen,
        {
            **selected,
            "summary": digest(calibration / "summary.json"),
            "protocol": digest(calibration / "protocol.json"),
            "analysis": digest(Path(__file__)),
        },
    )
    if test is None:
        return
    trial, scores, test_ids = read_run(test, "test", 442)
    if cal_ids & test_ids or any(
        trial[k] != protocol[k] for k in ("source", "solver", "risk_source", "budgets")
    ):
        raise ValueError("Overlapping designs or different repair protocol")
    names = {"risk_0.1", "independent_risk_0.1", "mixture", "candidate_oracle"}
    for methods in selected["selected"].values():
        names.update(methods.values())
    if "untreated" in names:
        baseline = scores["mixture"]
        scores["untreated"] = {
            **{
                k: (v if k == "designs" else 0)
                for k, v in baseline.items()
                if k != "views"
            },
            "views": {
                v: {
                    k: (n if k in ("broken", "damaged") else 0)
                    for k, n in counts.items()
                }
                for v, counts in baseline["views"].items()
            },
        }
    record_json(
        out / "test.json",
        {
            "frozen": digest(frozen),
            "test": digest(test / "summary.json"),
            "outcomes": {n: scores[n] for n in sorted(names)},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--test", type=Path)
    a = p.parse_args()
    run(a.calibration, a.out, a.test)
