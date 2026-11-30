"""Repeat the fixed cuff response study on the matched alternative avatars in the release."""

import argparse
import csv
from pathlib import Path

import yaml
from assets.bodies.body_params import BodyParameters
from test_cuff_wrist_memory import inspect, roster


def record(path, rows, fields):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def run(a):
    a.out.mkdir(parents=True, exist_ok=False)
    cases = []
    errors = []
    for c in ("broad", "replication", "fresh"):
        for pos, parts in roster(a.root, c, a.assembly, a.fresh):
            batch, shape, sid = parts
            if shape != "default_body":
                raise ValueError("Registered avatar changed")
            original = a.data.joinpath(*parts)
            alt = a.data / batch / "random_body" / sid
            cfg = sid + "_design_params.yaml"
            measure = sid + "_body_measurements.yaml"
            base = {"cohort": c, "position": pos}
            if not (alt / measure).is_file() or not (alt / cfg).is_file():
                cases.append({**base, "status": "missing_matched_input"})
                continue
            if (
                yaml.safe_load((original / cfg).read_text())["design"]
                != yaml.safe_load((alt / cfg).read_text())["design"]
            ):
                cases.append({**base, "status": "different_design"})
                continue
            old = 10 * BodyParameters(str(original / measure))["wrist"]
            new = 10 * BodyParameters(str(alt / measure))["wrist"]
            try:
                result, rows = inspect(alt, sid)
            except ValueError as exc:
                cases.append({**base, "status": str(exc)})
                continue
            cases.append(
                {
                    **base,
                    "status": "scored",
                    "wrist_changed": int(abs(old - new) > 1e-5),
                    "two_bit_bound_mm": new / 72,
                    **result,
                }
            )
            errors.extend({**base, **r} for r in rows)
    record(
        a.out / "cohorts.csv",
        cases,
        [
            "cohort",
            "position",
            "status",
            "wrist_changed",
            "two_bit_bound_mm",
            "authored_at_wrist",
            "eligible",
            "identical_sources",
            "identical_endpoints",
            "target_gap_mm",
            "endpoint_lower_bound_mm",
        ],
    )
    if errors:
        record(a.out / "errors.csv", errors, list(errors[0]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("root", "assembly", "fresh", "data", "out"):
        p.add_argument(f, type=Path)
    run(p.parse_args())
