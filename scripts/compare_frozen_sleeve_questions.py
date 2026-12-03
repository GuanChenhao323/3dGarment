"""Compare one source answer and frozen model declarations at identical executable actions."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

METHODS = {"width", "keep", "supplied", "geometry_ratio", "strict", "width_constrained"}
MODES = (
    "keep",
    "width",
    "model_interval",
    "ask_unresolved",
    "fixed_question",
    "midpoint_question",
)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def outcome(rows, pred):
    current = float(rows["geometry_ratio"]["choice"])
    w = rows["width"]
    candidate = float(w["choice"]) if w["choice"] else None
    truth = float(pred["truth"])
    if abs(float(rows["supplied"]["choice"]) - truth) > 1e-9:
        raise ValueError("Authored coefficient changed")
    inferred, executed = (
        float(v) if v else None for v in (pred["choice"], rows["strict"]["choice"])
    )
    if pred["source"] != "model" or inferred != executed:
        raise ValueError("Different model prediction")
    possible = (
        candidate is not None and not int(w["kept"]) and abs(candidate - current) > 1e-8
    )
    interval = (
        None
        if not pred["lo"] or not pred["hi"]
        else (float(pred["lo"]), float(pred["hi"]))
    )
    if interval and interval[0] > interval[1]:
        raise ValueError("Reversed declaration")

    def closer(value):
        return (value - (candidate + current) / 2) * (candidate - current) > 0

    model_answer = None
    if possible and interval and closer(interval[0]) == closer(interval[1]):
        model_answer = closer(interval[0])
    for mode in MODES:
        asked = False
        use = False
        if possible:
            if mode in ("model_interval", "ask_unresolved"):
                if model_answer is not None:
                    use = model_answer
                elif mode == "ask_unresolved":
                    asked = True
                    use = closer(truth)
            elif mode == "midpoint_question":
                asked = True
                use = closer(truth)
            elif mode == "fixed_question":
                asked = True
                # If both alternatives lie on the same side, the fixed answer gives no preference.
                use = (candidate > 1.1) != (current > 1.1) and (truth > 1.1) == (
                    candidate > 1.1
                )
        # The unconditional width arm exactly replays its frozen unavailable/keep handling.
        chosen = w if mode == "width" or use else rows["keep"]
        base = rows["keep"]
        yield {
            "mode": mode,
            "eligible": int(possible),
            "asked": int(asked),
            "used_width": int(
                chosen is w and not int(w["kept"]) and candidate is not None
            ),
            "model_resolved": int(model_answer is not None),
            "width": candidate,
            "observed": current,
            "truth": truth,
            "repair": int(chosen["repair"]),
            "edit": int(chosen["edit"]),
            "joint": int(chosen["joint"]),
            "base_repair": int(base["repair"]),
            "base_edit": int(base["edit"]),
            "base_joint": int(base["joint"]),
            "attainable_joint": max(int(base["joint"]), int(w["joint"])),
        }


def run(a):
    pred = {}
    for path in a.inferences:
        for r in read(path):
            if r["method"] != "strict":
                continue
            key = (r["block"], int(r["rank"]), r["view"])
            if key in pred:
                raise ValueError("Repeated inference")
            pred[key] = r
    scores = defaultdict(dict)
    for path in a.actions:
        for r in read(path):
            if r["gate"] != "three_mm":
                continue
            key = (r["block"], int(r["rank"]), r["view"])
            if r["method"] in scores[key]:
                raise ValueError("Repeated CAD grade")
            scores[key][r["method"]] = r
    if pred.keys() != scores.keys() or any(set(v) != METHODS for v in scores.values()):
        raise ValueError("Unmatched model and CAD roster")
    pairs = {(b, n) for b, n, v in scores}
    if len(pairs) != a.count or any(
        {v for bb, nn, v in scores if bb == b and nn == n} != set(a.views)
        for b, n in pairs
    ):
        raise ValueError("Unexpected views or number of designs")
    out = []
    for (b, n, v), rows in scores.items():
        out.extend(
            dict(block=b, rank=n, view=v, **r) for r in outcome(rows, pred[b, n, v])
        )
    with a.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, out[0])
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inferences", nargs="+", type=Path, required=True)
    p.add_argument("--actions", nargs="+", type=Path, required=True)
    p.add_argument("--views", nargs="+", required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
