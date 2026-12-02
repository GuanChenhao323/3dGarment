"""Choose a binary plain-sleeve calibration question from the requested CAD edit."""

import argparse
import json
import math
from pathlib import Path

from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from fit_whole_sleeve_opening import opening, whole_openings
from probe_program_cap_ambiguity import canonical
from sewable.core.pattern import load_garmentcode
from transfer_sleeve_witnesses import cap_edges


def plan(spec, arm, factor):
    if not all(math.isfinite(x) and x > 0 for x in (arm, factor)):
        raise ValueError("Expected positive arm length and fullness")
    raw = load_garmentcode(spec)
    caps = list(cap_edges(canonical(raw)).values())
    if len(caps) != 4:
        raise ValueError("Expected four sleeve cap interfaces")

    def intervals(q):
        # Only the reported bounds enter planning. The fallback geometry is not emitted.
        return whole_openings(
            raw, raw, caps, arm, plain=True, factor=q, program_bounds=True
        )[1]

    active = intervals(factor)
    supported = sorted(n for n in active if active[n]["clamped"])
    if not supported:
        return dict(ask=False, reason="no_clamped_panel", span_mm=0.0)

    def width(n):
        a, b = active[n]["interval_mm"]
        return b - a

    panel = max(supported, key=width)
    span = width(panel)
    if span <= 6:
        return dict(ask=False, reason="within_tolerance", span_mm=span)
    front = "right_sleeve_f"
    plain = intervals(1.0)
    if front not in plain:
        return dict(ask=False, reason="unsupported_reference", span_mm=span)
    lower, upper = plain[front]["interval_mm"]
    if upper - lower <= 1e-8:
        return dict(ask=False, reason="constant_reference", span_mm=span)
    torso = {t[0] for s, t in caps}

    def relation(name, q):
        fit = opening(raw, name, torso, arm)
        src = sum(raw.panels[name].edges[i].length() for i in fit["edges"])
        dest = sum(raw.edge(fit["partners"][i]).length() for i in fit["edges"])
        return arm - q * dest / src * fit["span"], fit["allowance"]

    slope, allow = relation(panel, factor)
    reference_slope, reference_allow = relation(front, 1.0)
    if min(slope, reference_slope) <= 0:
        return dict(ask=False, reason="unsupported_length_response", span_mm=span)
    midpoint = sum(active[panel]["interval_mm"]) / 2
    length_fraction = (midpoint + allow) / slope
    threshold = max(50.0, length_fraction * reference_slope - reference_allow)
    if not lower < threshold < upper:
        threshold = (lower + upper) / 2
    return dict(
        ask=True,
        span_mm=span,
        panel=panel,
        lower_mm=lower,
        upper_mm=upper,
        threshold_mm=threshold,
    )


def answer_bounds(query, upper_half):
    if not query["ask"]:
        return None
    return (
        (query["threshold_mm"], query["upper_mm"])
        if upper_half
        else (query["lower_mm"], query["threshold_mm"])
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("received", type=Path)
    p.add_argument("--arm-mm", type=float, required=True)
    p.add_argument("--target-fullness", type=float, required=True)
    p.add_argument(
        "--answer",
        choices=("yes", "no"),
        help="Is the plain right-front reach strictly greater than the reported threshold?",
    )
    p.add_argument(
        "--output", type=Path, help="Write a repaired cut after resolving the query"
    )
    a = p.parse_args()
    query = plan(read(a.received), a.arm_mm, a.target_fullness)
    if query["ask"]:
        query["question"] = (
            "On the same body, redraft the plain sleeve. Is its right-front horizontal "
            "reach from the hem line to the near cap endpoint greater than threshold_mm?"
        )
    if a.answer and (not query["ask"] or not a.output):
        p.error("An answer requires an active question and output path")
    if a.output:
        if query["ask"] and not a.answer:
            p.error("The source answer is needed for this edit")
        edit_file(
            a.received,
            a.output,
            a.arm_mm,
            a.target_fullness,
            absolute=True,
            program_bounds=True,
            plain_reach_range_mm=answer_bounds(query, a.answer == "yes"),
        )
    print(json.dumps(query, allow_nan=False))
