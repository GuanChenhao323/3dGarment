"""Verify scored drawings across independent jobs without exporting per-design records."""

import argparse
import math
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from draw_panel_links import replay
from draw_port_stream import checked
from grade_panel_links import METRICS
from grade_simultaneous import FIELDS


def bound(x, y):
    """Upper bound on L1 distance for every shared curve parameter after projection."""
    if x.kind != y.kind:
        raise ValueError("Curve type changed")
    if x.kind != "arc":
        return np.max(np.abs(np.array(x.pts) - np.array(y.pts)).sum(axis=1))
    _, r, a, u = x._angles()
    _, s, b, v = y._angles()
    # Bound the derivative of the difference by a speed gap plus an angular error.
    gap = abs(math.remainder(a - b, 2 * math.pi)) + abs(u - v)
    rate = abs(r * u - s * v) + min(abs(r * u), abs(s * v)) * gap
    if not rate:
        return abs(x.start - y.start).sum()
    # Any parameter is within 1/256 of one sampled point.
    return (
        max(abs(x.point(j / 128) - y.point(j / 128)).sum() for j in range(129))
        + math.sqrt(2) * rate / 256
    )


def motion(parent, item):
    initial, original = replay(parent)
    _, result = replay(item)
    return max(
        bound(x, y)
        for start in (initial, original)
        for k in start.panels
        for x, y in zip(start.panels[k].edges, result.panels[k].edges, strict=True)
    )


def compare(a, b, keys):
    diff = [k for k in keys if a[k] != b[k]]
    if diff:
        raise ValueError(f"Changed scores in {diff}")


def run(root):
    jobs = {
        "summary": "summarize_simultaneous",
        "grade": "grade_simultaneous",
        "supply": "supply_simultaneous",
        "guard_grade": "grade_panel_links",
        "supplied_guard_grade": "grade_panel_links",
        "audit": "audit_simultaneous",
        "decision_grade": "grade_shortening_decision",
        "draw": "draw_simultaneous",
        "guard": "draw_panel_links",
        "supplied_guard": "draw_panel_links",
    }
    sources = {k: inputs(root / k, "all", v)[1] for k, v in jobs.items()}
    complete = 0
    changed = [0, 0]
    maximum = [0.0, 0.0]
    for i in range(1, 501):
        name = f"case_{i:03d}.json"
        data = {k: checked(root / k, v, i) for k, v in sources.items()}
        m = data["summary"]
        g = data["grade"]
        s = data["supply"]
        direct = data["guard_grade"]
        oracle = data["supplied_guard_grade"]
        audit = data["audit"]
        decision = data["decision_grade"]
        if (
            m["hashes"]["grade"] != sources["grade"][name]
            or m["scores"] != g["scores"]
            or m["hashes"]["audit"] != sources["audit"][name]
            or audit["input"] != g["input"]
            or decision["input"][1] != sources["audit"][name]
        ):
            raise ValueError("Mixed summaries")
        pred = g["scores"]["joint_separate"]
        diag = decision["results"]["median"]
        if (
            diag["audit"] != audit["results"]["joint_separate"]
            or diag["metrics"]["failed"] != pred["pinned_over"]
            or direct["input"][0] != g["input"]
            or direct["input"][3] != sources["audit"][name]
        ):
            raise ValueError("Changed prediction")
        if not (
            bool(s["eligible"])
            == oracle["eligible"]
            == bool(decision["complete"])
            == bool(direct["complete"])
        ):
            raise ValueError("Different intervention cohort")
        if not direct["eligible"] or oracle["input"][0] != sources["supply"][name]:
            raise ValueError("Invalid repair cohort")
        check = [(direct, pred)]
        if s["eligible"]:
            complete += 1
            compare(s["scores"][s["owners"]["original"]], pred, FIELDS)
            check.append((oracle, s["scores"][s["owners"]["both"]]))
        for idx, (row, z) in enumerate(check):
            if (
                row["unseen"] != g["unseen"]
                or z["valid"] != row["stats"]["valid"]
                or z["t1_fail"] != row["stats"]["cut"]
            ):
                raise ValueError("Changed T1 or input")
            if row["stats"]["changed"]:
                changed[idx] += 1
                src = data["supply" if idx else "draw"]
                arm = "both" if idx else "separate"
                tag = "supplied_guard" if idx else "guard"
                if row["input"][1] != sources[tag][name]:
                    raise ValueError("Unrelated repair")
                maximum[idx] = max(
                    maximum[idx],
                    motion(src["entries"][src["owners"][arm]], data[tag]["entry"]),
                )
                before, after = row["results"]
                compare(before["scores"], z, METRICS)
                if (
                    before["pinned"] != after["pinned"]
                    or sum(before["pinned"]) != z["pinned_over"]
                ):
                    raise ValueError("Changed fixed references")
            elif row["results"]:
                raise ValueError("Undeclared change")
    if complete != 181:
        raise ValueError("Incomplete replay")
    print(
        "Conservative upper bounds in micrometres",
        *[math.ceil(x * 1000) for x in maximum],
    )
    if max(maximum) > 10:
        raise ValueError("Check continuous final motion")
    print(
        "Aligned 500 predictions and",
        complete,
        "interventions. Rematched changes",
        *changed,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
