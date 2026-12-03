"""Check the receiver's length edit against a single declared GarmentCode parameter change."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from score_generated_aipparel_sleeves import reorigin
from test_external_sleeve_length_handoffs import (
    lengthen,
    measurements,
    set_panel_reaches,
)
from test_paired_release_grading import score
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def run(a):
    registry = a.roster / "registration.json"
    reg = read(registry)
    rows = []
    for hist, key in (("plain", "published_plain"), ("gather", "cases")):
        for n, c in enumerate(reg[key], 1):
            gid = c["gid"]
            p = a.data.joinpath(*gid.split("__"))
            sid = p.name
            design = p / (sid + "_design_params.yaml")
            if (
                digest(design) != c["design"]
                or digest(p / (sid + "_specification.json")) != c["spec"]
            ):
                raise ValueError("Source changed")
            body = load_yaml(p / (sid + "_body_measurements.yaml"))["body"]
            cfg = load_yaml(design)["design"]
            arm = body["arm_length"] * 10
            base = native_spec(gid, p, None)
            altered = native_spec(gid, p, None, length_multiplier=1.35)
            b, y = load_garmentcode(base), load_garmentcode(altered)
            meta = {
                "history": hist,
                "rank": n,
                "registry": digest(registry),
                "length_fraction": cfg["sleeve"]["length"]["v"],
                "asymmetric": int(cfg["left"]["enable_asym"]["v"]),
                "cuff": cfg["sleeve"]["cuff"]["type"]["v"],
                "standing": int(cfg["sleeve"]["standing_shoulder"]["v"]),
            }
            orig, new = measurements(b, arm), measurements(y, arm)
            if not orig or not new:
                rows.append(dict(**meta, status="unmeasurable"))
                continue
            goals = {k: v[0] for k, v in new.items()}
            desired = goals["right_sleeve_f"]
            one = lengthen(base, arm, desired, "fraction")
            exact = set_panel_reaches(base, b, orig, goals)
            target = load_garmentcode(reorigin(altered))
            for method, doc in (
                ("unchanged", base),
                ("single_reach", one),
                ("four_reaches", exact),
            ):
                values = measurements(load_garmentcode(doc), arm)
                rows.append(
                    dict(
                        **meta,
                        method=method,
                        change_mm=desired - orig["right_sleeve_f"][0],
                        max_four_reach_error_mm=max(
                            abs(values[k][0] - g) for k, g in goals.items()
                        ),
                        **score(reorigin(doc), target),
                    )
                )
    save(a.out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "roster", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
