"""Test whether distinct legal sleeve lengths collapse to the same registered gathered paper."""

import argparse
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from audit_sleeve_floor_information import ordered
from bound_pattern_contour_distance import contour_bounds
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec, registered_spec
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from test_paired_release_grading import comparable
from test_published_sleeves_frozen_v2 import roster
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode
from sewable.gen.schema import geometry_text


def targets(a, b):
    x, y = map(load_garmentcode, (a, b))
    if not comparable(x, y):
        return {}
    bounds = contour_bounds(x, y)
    rigid = 0.0
    for k in x.panels:
        p, q = x.panels[k].vertices, y.panels[k].vertices

        def distances(v):
            return np.linalg.norm(v[:, None] - v, axis=-1)

        # If each candidate is within e after separate rigid fits, a labeled
        # vertex-pair distance can differ by at most 4e across both histories.
        rigid = max(rigid, float(np.abs(distances(p) - distances(q)).max()) / 4)
    return {"common_error_lower_mm": bounds["low"] / 2, "rigid_common_lower_mm": rigid}


def run(a):
    registry = read(a.frozen / "protocol.json")
    if registry["source"] != digest(a.study / "registration.json"):
        raise ValueError("Changed source enrollment")
    rows = []
    for n, h, c, q in roster(a):
        if h != "plain":
            continue
        d = a.dataset.joinpath(*c["gid"].split("__"))
        yaml = d / (d.name + "_design_params.yaml")
        if (
            digest(yaml) != c["design"]
            or digest(d / (d.name + "_specification.json")) != c["spec"]
        ):
            raise ValueError("Different released design")
        design = load_yaml(yaml)["design"]
        leaves = [design["sleeve"]["length"]]
        if design["left"]["enable_asym"]["v"]:
            leaves.append(design["left"]["sleeve"]["length"])
        k = leaves[0]["v"]
        factors = [(k + delta) / k for delta in (-0.04, 0.04, 0.01, 0.09)]
        legal = all(
            leaf["range"][0] <= leaf["v"] * mul <= leaf["range"][1]
            for mul in factors
            for leaf in leaves
        )
        info = {
            "rank": n,
            "legal": int(legal),
            "same_native": None,
            "same_geometry": None,
            "same_sorted_geometry": None,
            "operation": None,
            "common_error_lower_mm": None,
            "rigid_common_lower_mm": None,
        }
        if legal:
            draft = partial(native_spec, c["gid"], d)
            # Check that q reproduces the very donor used in the frozen prompts.
            ref = next(
                x
                for x in registry["cases"].values()
                if x["rank"] == n
                and x["history"] == h
                and x["condition"] == "substituted"
            )
            donor = Path(ref["receipt"])
            if digest(donor) != ref["paper_digest"]:
                raise ValueError("Changed donor")
            registered_spec(donor, draft(q))
            l, r = [draft(q, length_multiplier=m) for m in factors[:2]]
            info["same_native"] = int(ordered(l) == ordered(r))

            def text(doc):
                return geometry_text(
                    load_garmentcode(doc), stitch_lengths=True, include_placement=True
                )

            info["same_geometry"] = int(text(l) == text(r))
            info["same_sorted_geometry"] = int(text(ordered(l)) == text(ordered(r)))
        for op, idx in (("repair", 0), ("length_edit", 2)):
            result = (
                targets(
                    draft(None, length_multiplier=factors[idx]),
                    draft(None, length_multiplier=factors[idx + 1]),
                )
                if legal
                else {}
            )
            rows.append({**info, "operation": op, **result})
    with TemporaryDirectory(dir=a.output.parent) as t:
        f = Path(t) / "results.csv"
        save(f, rows)
        f.replace(a.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "frozen", "output"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
