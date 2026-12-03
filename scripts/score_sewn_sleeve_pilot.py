"""Score independently coded physical specimens after the operator releases the key."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean

NOMINAL = {200, 220, 240, 264}
DECODED = {202.5, 222.75, 237.5, 261.25}
MEASURES = (
    "cap_mm",
    "receiver_mm",
    "center_path_mm",
    "mark_mismatch_mm",
    "drop1_mm",
    "depth1_mm",
    "drop2_mm",
    "depth2_mm",
)


def table(p):
    with p.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def indexed(path):
    rows = table(path)
    out = {r["code"].strip(): r for r in rows}
    if not out or "" in out or len(out) != len(rows):
        raise ValueError("Missing or duplicated specimen code")
    return out


def load(readings, key):
    obs = indexed(readings)
    labels = indexed(key)
    if set(obs) != set(labels):
        raise ValueError("Measurement and key codes differ")
    samples = {}
    for code, r in obs.items():
        label = labels[code]
        length = float(label["length_mm"])
        role = label["role"]
        cut = (role, length)
        if cut in samples:
            raise ValueError("Duplicate length and role")
        raw = {k: float(r[k]) for k in MEASURES if k != "center_path_mm"}
        central = r.get("center_path_mm", "").strip()
        if central or len(obs) == 12:
            raw["center_path_mm"] = float(central)
            if raw["center_path_mm"] <= 0:
                raise ValueError("Central material path must be positive")
        if (
            not all(math.isfinite(v) for v in raw.values())
            or min(raw[k] for k in ("cap_mm", "receiver_mm")) <= 0
            or raw["mark_mismatch_mm"] < 0
        ):
            raise ValueError("Invalid specimen measurement")
        points = [(raw[f"drop{i}_mm"], raw[f"depth{i}_mm"]) for i in (1, 2)]
        samples[cut] = {
            "code": code,
            "points": points,
            "center": tuple(map(mean, zip(*points, strict=True))),
            "repeat_mm": math.dist(*points),
            "cut_error_mm": raw["cap_mm"] - length,
            "receiver_error_mm": raw["receiver_mm"] - 200,
            "center_path_mm": raw.get("center_path_mm"),
            "mark_mismatch_mm": raw["mark_mismatch_mm"],
        }
    base = {(r, l) for r in ("reference", "test") for l in NOMINAL}
    extra = {("decoded", l) for l in DECODED}
    if set(samples) not in (base, base | extra):
        raise ValueError("Use the complete eight-specimen or twelve-specimen protocol")
    return samples


def compare(samples, expected, alt, selected, alternative):
    target = samples["reference", expected]
    other = samples["reference", alt]
    sample = samples["decoded" if selected in DECODED else "test", selected]
    control = samples["decoded" if alternative in DECODED else "test", alternative]
    control_error = math.dist(control["center"], target["center"])
    d = math.dist(sample["center"], target["center"])
    b = math.dist(sample["center"], other["center"])
    margins = [
        math.dist(p, r) - math.dist(p, t)
        for p in sample["points"]
        for r in other["points"]
        for t in target["points"]
    ]
    return {
        "specimen": sample["code"],
        "reference": target["code"],
        "selected_mm": selected,
        "reference_mm": expected,
        "hem_error_mm": d,
        "other_reference_error_mm": b,
        "alternative_mm": alternative,
        "alternative_to_reference_error_mm": control_error,
        "reference_prefers_chosen": int(d < control_error),
        "reference_tie": int(d == control_error),
        "correct": int(d < b),
        "tie": int(d == b),
        "min_remount_margin_mm": min(margins),
        "remount_robust": int(min(margins) > 0),
        "repeat_mm": sample["repeat_mm"],
        "cut_error_mm": sample["cut_error_mm"],
        "receiver_error_mm": sample["receiver_error_mm"],
        "measured_center_path_mm": sample["center_path_mm"],
        "mark_mismatch_mm": sample["mark_mismatch_mm"],
    }


def score(samples, decision_file):
    # The archived policies and the numerical study use the same printed cutting lengths.
    decisions = {}
    for r in table(decision_file):
        k = int(r["source"]), int(r["receipt"]), r["method"], r["phase"]
        l = float(r["cut_mm"])
        if l != decisions.setdefault(k, l):
            raise ValueError("Changing cut between numerical starts")
    extra = len(samples) == 12
    expected_count = 0
    for source in (200, 240):
        for receipt in (200, 240):
            for method in ("keep", "supplied", "matched", "swapped"):
                if not extra and method in ("matched", "swapped"):
                    continue
                for ph, x in (("repair", 1.0), ("edit", 1.1)):
                    expected = round(source * x)
                    alt = round((440 - source) * x)
                    chosen = decisions[source, receipt, method, ph]
                    alternative = (
                        decisions[440 - source, receipt, method, ph]
                        if method in ("matched", "swapped")
                        else (expected if chosen == alt else alt)
                    )
                    yield {
                        "source_mm": source,
                        "receipt_mm": receipt,
                        "method": method,
                        "phase": ph,
                        **compare(samples, expected, alt, chosen, alternative),
                    }
                    expected_count += 1
    if len(decisions) != 32 or expected_count != (32 if extra else 16):
        raise ValueError("Incomplete cutting decisions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("readings", "key", "decisions", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    records = list(score(load(a.readings, a.key), a.decisions))
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, records[0])
        w.writeheader()
        w.writerows(records)
