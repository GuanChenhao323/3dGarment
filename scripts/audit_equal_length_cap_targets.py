"""Verify byte identity, outline crossings, and metric separation of paired sleeve targets."""

import argparse
from pathlib import Path

from audit_frozen_native_side_intents import SIDES
from bound_pattern_contour_distance import edge_bounds
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from restore_marked_sleeve_curves import cap_refs
from test_equal_length_cap_histories import reflect, signs
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table
from test_source_relative_sleeve_substitution import relative
from test_unilateral_hidden_gather_amount import observed

from sewable.compile.geom import self_intersections
from sewable.core.pattern import load_garmentcode
from sewable.core.sleeve_measurement import pack_measured_pair


def crossings(pattern, tol):
    return sum(
        len(self_intersections(pattern.panels[f"{side}_sleeve_{half}"].outline(tol)))
        for side in SIDES
        for half in ("f", "b")
    )


def audit(a):
    plan = a.cohort / "protocol.json"
    parent = a.trial / "protocol.json"
    if read(parent)["cohort"] != digest(plan) or read(parent)["code"] != digest(
        Path(__file__).with_name("test_equal_length_cap_histories.py")
    ):
        raise ValueError("Wrong source experiment")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {"parent": digest(parent), "code": digest(Path(__file__))},
    )
    rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        act = prepare_actions(a.data, item)
        before = act.draft(act.declared)
        after = act.draft(act.future(act.declared))
        for side in SIDES:
            sources = [act.source, reflect(act.source, side)]
            packets = [
                pack_measured_pair(act.declared, observed(s, fine=True)[0], act.bounds)
                for s in sources
            ]
            signed = [
                packet[:2] + signs(s)
                for packet, s in zip(packets, sources, strict=True)
            ]
            for stage, pair in (
                ("repair", sources),
                ("edit", [relative(s, before, after) for s in sources]),
            ):
                pats = [load_garmentcode(x) for x in pair]
                edges = [p.edge(cap_refs(p)[f"{side}_sleeve_f"]) for p in pats]
                lo, hi = edge_bounds(*edges, 0.025, 0)
                rows.append(
                    {
                        "rank": rank,
                        "side": side,
                        "stage": stage,
                        "same_measured_packet": int(packets[0] == packets[1]),
                        "same_signed_packet": int(signed[0] == signed[1]),
                        "published_cross_0p1": crossings(pats[0], 0.1),
                        "revised_cross_0p1": crossings(pats[1], 0.1),
                        "published_cross_0p025": crossings(pats[0], 0.025),
                        "revised_cross_0p025": crossings(pats[1], 0.025),
                        "length_difference_mm": abs(
                            edges[0].length() - edges[1].length()
                        ),
                        "hausdorff_low_mm": lo,
                        "hausdorff_high_mm": hi,
                    }
                )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "cohort", "trial", "out"):
        p.add_argument(key, type=Path)
    audit(p.parse_args())
