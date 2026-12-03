"""Evaluate the source-only ruler on published plain and gathered designs selected without using seam excess."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from sleeve_source_seam_measurements import features, guarded_class
from test_shared_sleeve_reach_families import save

from sewable.core.pattern import load_garmentcode


def run(a):
    registry = read(a.study / "registration.json")
    if (
        registry["protocol"] != digest(a.study / "protocol.json")
        or registry["screened"] != 1200
    ):
        raise ValueError("Wrong cohort")
    rows = []
    for h, roster in (
        ("gather", registry["cases"]),
        ("plain", registry["published_plain"]),
    ):
        for n, c in enumerate(roster, 1):
            f = a.dataset.joinpath(*c["gid"].split("__"))
            p = f / (f.name + "_specification.json")
            if digest(p) != c["spec"]:
                raise ValueError("Registered source changed")
            try:
                obs = next(
                    x
                    for x in features(load_garmentcode(read(p)))
                    if x["measure"] == "full" and x["round_mm"] == 0.1
                )
            except ValueError as ex:
                if str(ex) != "Unsupported segmented correspondence":
                    raise
                obs = None
            z = round(obs["mean_excess_mm"] * 40) / 40 if obs else None
            auto = guarded_class(z, obs["segments"]) if obs else None
            rows.append(
                {
                    "rank": n,
                    "history": h,
                    "declared_ratio": c["truth"],
                    "ordinal": c["ordinal"],
                    "mean_excess_mm": z,
                    "fine_correct": int(
                        z is not None and (z > 0.05) == (h == "gather")
                    ),
                    "ask": int(auto is None),
                    "guarded_correct": int(auto is None or auto == (h == "gather")),
                }
            )
    save(a.out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
