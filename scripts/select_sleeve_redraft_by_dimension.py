"""Use one rounded desired target dimension to choose between two registered redrafts."""

import argparse
import csv
import math
from pathlib import Path


def read(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def rounds(x, step):
    return math.floor(x / step + 0.5)


def readings(path, label):
    out = {}
    for r in read(path):
        if r["source"] != label:
            continue
        group = out.setdefault(int(r["rank"]), {})
        if r["feature"] == "unavailable":
            continue
        if r["feature"] in group:
            raise ValueError("Repeated candidate dimension")
        group[r["feature"]] = float(r["mm"])
    return out


def question(x, y, step, name):
    common = sorted(x.keys() & y.keys())
    if not common:
        return None
    if name is None:
        name = max(common, key=lambda k: abs(x[k] - y[k]))
    else:
        if name not in common:
            return None
    return name if rounds(x[name], step) != rounds(y[name], step) else None


def run(a):
    now = readings(a.current, "candidate")
    old = readings(a.older, "candidate")
    ref = readings(a.current, "reference")
    base = read(a.grades)
    if (
        set(now) != set(old)
        or set(now) != set(ref)
        or set(now) != {int(x["rank"]) for x in base}
    ):
        raise ValueError("Different rosters")
    methods = {"fixed_front_cap_chord": "f_cap_chord", "adaptive": None}
    if a.fixed_bends:
        methods.update(
            fixed_front_bend="f_chord_to_cap_50", fixed_back_bend="b_chord_to_cap_50"
        )
    rows = []
    for r in base:
        n = int(r["rank"])
        initial = "current" if r["selected"] == "1.15.3" else "older"
        for step in (1, 5):
            for method, site in methods.items():
                feature = question(now[n], old[n], step, site)
                picked = initial
                answered = tie = False
                if feature is not None and feature in ref[n]:
                    answered = True
                    z = rounds(ref[n][feature], step)
                    errors = [
                        abs(z - rounds(p[feature], step)) for p in (now[n], old[n])
                    ]
                    tie = errors[0] == errors[1]
                    if not tie:
                        picked = "current" if errors[0] < errors[1] else "older"
                rows.append(
                    {
                        "rank": n,
                        "precision_mm": step,
                        "method": method,
                        "feature": feature,
                        "asked": int(feature is not None),
                        "answered": int(answered),
                        "tie": int(tie),
                        "current_prediction_mm": now[n].get(feature),
                        "older_prediction_mm": old[n].get(feature),
                        "target_reading_mm": step * rounds(ref[n][feature], step)
                        if answered
                        else None,
                        "source_selected": initial,
                        "selected": picked,
                        "source_only_target_pass": r["selected_target"],
                        "target_pass": r[picked + "_target"],
                        "source_pass": r[picked + "_source_pass"],
                        "joint": int(r[picked + "_source_pass"])
                        * int(r[picked + "_target"]),
                        "oracle_either": r["oracle_either"],
                    }
                )
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("current", "older", "grades", "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--fixed-bends",
        action="store_true",
        help="Additionally test the fixed mid-arc chord offsets on front and back panels",
    )
    run(p.parse_args())
