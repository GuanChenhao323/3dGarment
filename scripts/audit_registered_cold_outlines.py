"""Localize native flat-panel warnings for every already registered cold cut."""

import argparse
from pathlib import Path

from assemble_routed_seam_memory import BoxMesh
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_published_single_gather_edits import atomic_table

from sewable.compile.geom import self_intersections
from sewable.core.pattern import load_garmentcode


def run(a):
    plan = a.trial / "protocol.json"
    ledger = read(plan)
    if ledger["settings"] != digest(a.trial / "release_config.yaml") or ledger[
        "cut_routes"
    ] != digest(a.trial / "routes.csv"):
        raise ValueError("Mismatched registered geometry")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "trial": digest(plan),
            "code": digest(Path(__file__)),
            "checks": [
                "GarmentCode native intersecting edges",
                "proper outline crossings at 0.1 and 0.025 mm",
            ],
        },
    )
    scale = load_yaml(a.trial / "release_config.yaml")["sim"]["config"][
        "resolution_scale"
    ]
    rows = []
    done = {}
    for r in table(a.trial / "routes.csv"):
        for role in ("cut", "reference"):
            key = r[role]
            if key not in done:
                (spec,) = (a.trial / "cuts" / key).glob("*_specification.json")
                native = BoxMesh(str(spec), scale)
                pat = load_garmentcode(read(spec))
                affected = []
                for name, p in pat.panels.items():
                    warning = int(native._is_panel_self_intersecting(name))
                    coarse = len(self_intersections(p.outline(0.1)))
                    fine = len(self_intersections(p.outline(0.025)))
                    if warning or coarse or fine:
                        affected.append((name, warning, coarse, fine))
                done[key] = affected
            bad = done[key]
            rows.append(
                {
                    "rank": r["rank"],
                    "method": r["method"],
                    "stage": r["stage"],
                    "role": role,
                    "native_panels": "|".join(name for name, w, _, _ in bad if w),
                    "coarse_panels": "|".join(name for name, _, c, _ in bad if c),
                    "fine_panels": "|".join(name for name, _, _, f in bad if f),
                    "fine_crossings": sum(f for _, _, _, f in bad),
                    "sleeve_crossings": sum(
                        f for name, _, _, f in bad if "_sleeve_" in name
                    ),
                }
            )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("trial", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
