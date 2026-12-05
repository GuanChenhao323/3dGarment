"""Trace one diagnosed blind mixed repair from flat paper through cold garment assembly."""

import argparse
from pathlib import Path

from assemble_missed_mixed_gather import prepare_settings, simulate_routes, store
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_blind_mixed_cap_repair import decode, flip_mask, records
from test_blind_sleeve_displacements import receive
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table, metric
from test_unilateral_hidden_gather_amount import observed


def run(a):
    plan = a.cohort / "protocol.json"
    cohort = read(plan)
    if cohort["positions"] != [1729, 1878] or any(
        read(root / "protocol.json").get(key) != digest(plan)
        for root, key in ((a.absolute, "cohort"), (a.displacement, "plan"))
    ):
        raise ValueError("Mixed-repair studies use different garments")
    item = cohort["roster"][0]
    sample = a.data.joinpath(*item["gid"].split("__"))
    sim = prepare_settings(a, sample)
    act = prepare_actions(a.data, item, (1.0, 1.5))
    incoming = flip_mask(act.incoming, "11")
    wire = records(act.source, act.bounds, act.declared)["shape_offset"]
    ratios, flags = observed(incoming, fine=True)
    absolute = decode(
        "shape_offset", wire, incoming, ratios, flags, act.bounds, act.draft
    )
    direct = receive(wire, incoming, act.bounds, act.draft, "measured_ratio")[:2]
    routes = []
    for method, docs, folder in (
        ("shape_offset", absolute, a.absolute),
        ("measured_ratio", direct, a.displacement),
    ):
        (previous,) = [
            r
            for r in table(folder / "r001.csv")
            if (r["arm"], r["history"], r["method"])
            == ("both_amount_and_shape", "00", method)
        ]
        for stage, cut, target in zip(
            ("repair", "edit"), docs, (act.source, act.target), strict=True
        ):
            scored = metric(cut, target)
            if abs(scored["sleeve_mm"] - float(previous[stage + "_mm"])) > 1e-7:
                raise ValueError(
                    "Reconstructed cut does not match blind CAD experiment"
                )
            routes.append(
                {
                    "rank": 1,
                    "method": method,
                    "stage": stage,
                    "source_mask": "11",
                    "paper_pass": scored["full"],
                    "paper_mm": scored["sleeve_mm"],
                    "cut": store(a.out, sample.name, cut).parent.name,
                    "reference": store(a.out, sample.name, target).parent.name,
                }
            )
    atomic_table(a.out / "routes.csv", routes)
    record_json(
        a.out / "protocol.json",
        {
            "rank": 1,
            "cohort": digest(plan),
            "selection": "diagnosed absolute-template failure, published source, both amount and shape changed",
            "absolute": digest(a.absolute / "r001.csv"),
            "displacement": digest(a.displacement / "r001.csv"),
            "cut_routes": digest(a.out / "routes.csv"),
            "settings": digest(a.config),
            "reference": digest(a.reference / "protocol.json"),
            "code": digest(Path(__file__)),
        },
    )
    if not a.prepare_only:
        simulate_routes(a, sample, sim, routes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in (
        "data",
        "cohort",
        "absolute",
        "displacement",
        "reference",
        "system",
        "body",
        "texture",
        "out",
    ):
        parser.add_argument(k, type=lambda s: Path(s).resolve())
    parser.add_argument("--prepare-only", action="store_true")
    run(parser.parse_args())
