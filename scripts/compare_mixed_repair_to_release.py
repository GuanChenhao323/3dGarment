"""Compare the registered mixed-intent repair and the unedited cold source against the archived drape."""

import argparse
from pathlib import Path
from compare_unilateral_assembly_to_release import compare_repair_routes
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from summarize_sleeve_material_repair import read as table


def run(a):
    study = read(a.assembly / "protocol.json")
    if "selection" in study:
        selection_file = a.assembly.parent / "protocol.json"
        selection = read(selection_file)
        if (
            digest(selection_file) != study["selection"]
            or selection["cohort"] != study["cohort"]
            or study["rank"] not in selection["eligible"]
        ):
            raise ValueError("Different registered rescue cohort")
        contacts_hash = selection["contacts"]
    else:
        contacts_hash = study["inputs"][2]
    if (
        study["cohort"] != digest(a.cohort / "protocol.json")
        or contacts_hash != digest(a.contacts / "scores.csv")
        or study["cut_routes"] != digest(a.assembly / "routes.csv")
        or study["settings"] != digest(a.assembly / "release_config.yaml")
    ):
        raise ValueError("Unmatched paired assembly")
    rank = study["rank"]
    src = read(a.cohort / "protocol.json")["roster"][rank - 1]
    sample = a.data.joinpath(*src["gid"].split("__"))
    (row,) = [r for r in table(a.contacts / "scores.csv") if int(r["rank"]) == rank]
    if (
        row["valid"] != "1"
        or row["source_mask"] != src["mask"]
        or row["pose"] != digest(sample / (sample.name + "_sim.ply"))
        or row["rest"] != digest(sample / (sample.name + "_boxmesh.ply"))
    ):
        raise ValueError("Unverified archive or collider contact")
    routes = [
        dict(r, changed="both_plain")
        for r in table(a.assembly / "routes.csv")
        if r["stage"] == "repair"
    ]
    compare_repair_routes(a.assembly, sample, rank, routes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "cohort", "contacts", "assembly"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
