"""Find two cap profiles with the same length, a shared signed mark and a common receipt."""

import argparse
from pathlib import Path

import numpy as np
from bound_pattern_contour_distance import edge_bounds
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
from sleeve_curve_witness import MARKS, arc_length, encode
from test_external_sleeve_length_handoffs import lengthen, measurements
from test_paired_release_grading import score
from test_shared_sleeve_reach_families import save
from test_sleeve_curve_witness import front_caps, recover, set_caps

from sewable.core.geometry import polygon_self_intersections
from sewable.core.pattern import load_garmentcode


def alternative(coords, chord):
    # Null direction of the second row of MARKS, so the location at t=2/3 is fixed.
    change = np.array([1.0, -0.5])
    length = arc_length(coords, chord)

    def value(offset):
        result = coords.copy()
        result[:, 1] += offset * change
        return result

    def residual(offset):
        return arc_length(value(offset), chord) - length

    limit = 0.35 * chord
    minimum = minimize_scalar(residual, bounds=(-limit, limit), method="bounded").x
    far = -limit if minimum < 0 else limit
    if residual(minimum) > -1e-5 or residual(far) < 0:
        return None
    root = brentq(residual, min(far, minimum), max(far, minimum))
    return value(root)


def evaluate_pair(doc, arm):
    p = load_garmentcode(doc)
    roles = front_caps(p, arm)
    if roles is None:
        return {"status": "noncubic"}
    coords = {s: f.coordinates(p.edge(ref)) for s, (ref, f) in roles.items()}
    other = {s: alternative(c, roles[s][1].chord) for s, c in coords.items()}
    if any(c is None for c in other.values()):
        return {"status": "no_second_bilateral_root"}
    alt = set_caps(doc, p, roles, other)
    mid = set_caps(doc, p, roles, {s: (c + other[s]) / 2 for s, c in coords.items()})
    q = load_garmentcode(alt)
    mats = {}
    for label, pattern in (("source", p), ("alternative", q)):
        r = front_caps(pattern, arm)
        mats[label] = {s: f.coordinates(pattern.edge(ref)) for s, (ref, f) in r.items()}
    len_gap = max(
        abs(q.edge(ref).length() - p.edge(ref).length()) for ref, _ in roles.values()
    )
    mark_gap = max(
        abs((MARKS @ (mats["source"][s] - mats["alternative"][s])[:, 1])[1])
        for s in roles
    )
    if max(len_gap, mark_gap) > 1e-5:
        raise ValueError("Serialized lengths or marks differ")
    exact_gap = max(
        abs(
            quad(
                lambda t: np.linalg.norm(q.edge(ref).deriv(t)),
                0,
                1,
                epsabs=1e-9,
                epsrel=1e-12,
            )[0]
            - quad(
                lambda t: np.linalg.norm(p.edge(ref).deriv(t)),
                0,
                1,
                epsabs=1e-9,
                epsrel=1e-12,
            )[0]
        )
        for ref, _ in roles.values()
    )
    equal_packet = all(
        encode(method, mats["source"][s], frame.chord)
        == encode(method, mats["alternative"][s], frame.chord)
        for s, (_, frame) in roles.items()
        for method in ("sewn_length", "one_mark")
    )
    simple = all(
        not polygon_self_intersections(pattern.panels[ref[0]].outline(0.05))
        for pattern in (p, q, load_garmentcode(mid))
        for ref, _ in roles.values()
    )

    def lower(a, b):
        return max(
            edge_bounds(a.edge(ref), b.edge(ref), 0.04, 0)[0]
            for ref, _ in roles.values()
        )

    separation = lower(p, q)
    reach = measurements(p, arm)["right_sleeve_f"][0] + 100
    drafts = [lengthen(x, arm, reach, "fraction", fixed_wrist=True) for x in (doc, alt)]
    future = lower(*(load_garmentcode(x) for x in drafts))
    final = {}
    for label, original, target in zip(
        ("source", "alternative"), (p, q), drafts, strict=True
    ):
        packets = {
            s: encode("two_marks", mats[label][s], f.chord)
            for s, (_, f) in roles.items()
        }
        restored = recover(mid, arm, "two_marks", packets)
        edited = lengthen(restored, arm, reach, "fraction", fixed_wrist=True)
        final[label] = int(
            score(restored, original)["full"]
            and score(edited, load_garmentcode(target))["full"]
        )
    return {
        "status": "paired",
        "max_length_gap_mm": len_gap,
        "quadrature_check_gap_mm": exact_gap,
        "equal_archived_words": int(equal_packet),
        "max_mark_gap_mm": mark_gap,
        "simple_sampled_outlines": int(simple),
        "source_separation_low_mm": separation,
        "edited_separation_low_mm": future,
        "two_mark_both_histories": final["source"] * final["alternative"],
    }


def run(a):
    reg = a.roster / "registration.json"
    r = read(reg)
    manifest = read(a.source / "input_manifest.json")
    if manifest["registry"] != digest(reg):
        raise ValueError("Wrong source manifest")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "registry": digest(reg),
            "max_first_handle_offset": 0.35,
            "check": "bilateral other root, same total arc and signed mark; common arithmetic handle midpoint; preserve cap under 100 mm increase",
        },
    )
    rows = []
    for item in manifest["rows"]:
        if item["mode"] != "intact" or item["rank"] > a.per_class:
            continue
        h, n = item["history"], item["rank"]
        c = r["cases" if h == "gather" else "published_plain"][n - 1]
        folder = a.dataset.joinpath(*c["gid"].split("__"))
        arm = (
            10
            * load_yaml(folder / (folder.name + "_body_measurements.yaml"))["body"][
                "arm_length"
            ]
        )
        f = a.source / item["relative"]
        if digest(f) != item["source_sha256"]:
            raise ValueError("Changed source")
        rows.append({"history": h, "rank": n, **evaluate_pair(read(f), arm)})
    if len(rows) != a.per_class * 2:
        raise ValueError("Incomplete input group")
    save(a.out / f"scores{len(rows)}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("dataset", "roster", "source", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--per-class", type=int, choices=(1, 12), default=12)
    run(p.parse_args())
