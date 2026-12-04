"""Replay a fixed lower-bound tolerance and archived length measurements on the same plain sleeve."""

import numpy as np
from archived_sleeve_ratio import joins
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from fit_whole_sleeve_opening import opening
from resolve_plain_sleeve_reach import right_front
from semantic_sleeve_edit import emphasize
from test_archived_sleeve_reach import evidence
from test_paired_release_grading import score

from sewable.core.pattern import load_garmentcode

METHODS = ("midpoint", "always_floor", "floor_bit", "residue3", "rounded_mm")


def run_case(n, target, arm, inc, baseline, prior, w, tolerance):
    if not np.isfinite(tolerance) or not 1e-4 <= tolerance <= 1:
        raise ValueError("Tolerance must be between 0.0001 and 1 mm")
    recovered = 0
    reach_observed = None
    interval = None
    rigid = None
    if baseline is not None:
        raw = load_garmentcode(read(inc))
        torso = {t[0] for s, t in joins(raw)[1].values()}
        names = {s[0] for s, t in joins(raw)[1].values()}
        basepat = load_garmentcode(read(baseline))
        rigid = 0.0
        for name in sorted(names):
            p, q = (x.panels[name].vertices for x in (basepat, target))
            if p.shape != q.shape:
                raise ValueError("Changed vertex indexing")

            def distances(x):
                return np.linalg.norm(x[:, None] - x, axis=-1)

            rigid = max(rigid, float(np.abs(distances(p) - distances(q)).max() / 2))
            old = opening(raw, name, torso, arm)
            fit = opening(raw, name, torso, arm, floor_tolerance_mm=tolerance)
            if old is None and fit is not None:
                recovered += 1
                if name == "right_sleeve_f":
                    reach_observed = abs(
                        raw.panels[name].vertices[fit["near"], 0] - fit["hem_x"]
                    )
        if recovered:
            mid = w / "tolerant_mid.json"
            details = edit_file(
                inc,
                mid,
                arm,
                1,
                absolute=True,
                program_bounds=True,
                floor_tolerance_mm=tolerance,
            )
            interval = details.get("right_sleeve_f", {}).get("interval_mm")
    result = []
    for name in ("original", *METHODS):
        r, e = (int(prior[k]["full"]) for k in ("repair", "edit"))
        error = prior["repair"]["sleeve_mm"] or None
        cap = prior["repair"]["cap_mm"] or None
        bits = 0
        used = False
        measured = None
        if recovered and name != "original":
            cut = mid
            if name != "midpoint" and interval and interval[1] - interval[0] > 6:
                if name != "always_floor":
                    dim = right_front(target, arm)
                    measured = dim[0] if dim is not None else None
                bounds, bits, _ = evidence(name, measured, *interval)
                if bounds is None:
                    bounds = (50.0, 50.5)
                else:
                    used = True
                cut = w / (name + "_tol.json")
                edit_file(
                    inc,
                    cut,
                    arm,
                    1,
                    absolute=True,
                    program_bounds=True,
                    plain_reach_range_mm=bounds,
                    project_evidence=True,
                    floor_tolerance_mm=tolerance,
                )
            ed = w / (name + "_tol_edit.json")
            emphasize(cut, arm, ed, False)
            s = score(read(cut), target)
            r, e = s["full"], score(read(ed), target)["full"]
            error, cap = s["sleeve_mm"], s["cap_mm"]
        result.append(
            {
                "rank": n,
                "method": name,
                "tolerance_mm": tolerance,
                "recovered_panels": recovered,
                "incoming_reach_mm": reach_observed,
                "original_rigid_lower_mm": rigid,
                "source_reach_mm": measured,
                "interval_lo_mm": interval[0] if interval else None,
                "interval_hi_mm": interval[1] if interval else None,
                "bits": bits,
                "interval_applied": int(used),
                "repair": r,
                "edit": e,
                "joint": r * e,
                "sleeve_upper_mm": error,
                "cap_mm": cap,
            }
        )
    return result
