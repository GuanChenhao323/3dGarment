"""Test whether identical complete native cuts and finished lengths determine cuff allocation."""

import argparse
from itertools import combinations
from pathlib import Path

from audit_sleeve_floor_information import ordered
from bound_pattern_contour_distance import contour_bounds
from edit_finished_sleeve_band import RIGHT, band_heights, edit
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from score_generated_aipparel_sleeves import reorigin
from test_external_sleeve_length_handoffs import measurements
from test_paired_release_grading import score
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode

LIMITS = (0.1, 0.15, 0.2, 0.25, 0.3)


def length(doc, arm):
    p = load_garmentcode(doc)
    return measurements(p, arm)["right_sleeve_f"][0] + band_heights(p)[RIGHT]


def trial(c, data):
    folder = data / c["gid"]
    sid = folder.name
    gid = c["gid"].replace("/", "__")
    params = folder / (sid + "_design_params.yaml")
    body = folder / (sid + "_body_measurements.yaml")
    if digest(params) != c["design"] or digest(body) != c["body"]:
        raise ValueError("Changed registered design")
    arm = 10 * load_yaml(body)["body"]["arm_length"]
    leaf = load_yaml(params)["design"]["sleeve"]["length"]

    def draft(setting, fraction):
        if not leaf["range"][0] <= setting <= leaf["range"][1]:
            raise ValueError("Length outside declared range")
        return native_spec(
            gid,
            folder,
            None,
            length_multiplier=setting / leaf["v"],
            cuff_limit_fraction=fraction,
        )

    sources = [ordered(draft(0.1, f)) for f in LIMITS]
    identical = all(s == sources[0] for s in sources)
    rows = []
    source = sources[0]
    for label, setting in (("small", 0.12), ("large", 1.0)):
        docs = [draft(setting, f) for f in LIMITS]
        targets = [load_garmentcode(reorigin(d)) for d in docs]
        totals = [length(d, arm) for d in docs]
        same_length = max(totals) - min(totals)
        desired = totals[0]
        separations = [contour_bounds(a, b)["low"] for a, b in combinations(targets, 2)]
        pre = {
            "rank": c["rank"],
            "intervention": label,
            "identical_input": int(identical),
            "total_span_mm": same_length,
            "common_total_mm": desired,
            "min_pair_separation_mm": min(separations),
            "max_pair_lower_bound_mm": max(separations),
        }
        # Predictions are made from the common paper, common request and the five public alternatives.
        possible = [edit(source, arm, desired, cap=f * arm) for f in LIMITS]
        heights = [band_heights(load_garmentcode(d))[RIGHT] for d in possible]
        trigger = max(heights) - min(heights) > 6
        for j, ref in enumerate(targets):
            for method, k, bits in (
                ("common_middle", 2, 0),
                ("always_record", j, 3),
                ("conditional_record", j if trigger else 2, 3 if trigger else 0),
            ):
                rows.append(
                    dict(
                        **pre,
                        limit_class=j,
                        method=method,
                        extra_bits=bits,
                        **score(reorigin(possible[k]), ref),
                    )
                )
    return rows


def main(a):
    cases = read(a.roster / "registration.json")["cases"]
    rows = []
    for c in cases:
        rows.extend(trial(c, a.data))
    save(a.out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "roster", "out"):
        p.add_argument(k, type=Path)
    main(p.parse_args())
