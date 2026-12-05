"""Cold-assemble the first localized sleeve repair and its next edit on both sides."""

import argparse
from copy import deepcopy
from pathlib import Path

from assemble_missed_mixed_gather import prepare_settings, simulate_routes, store
from audit_frozen_native_side_intents import SIDES
from edit_matched_cap_intents import read
from exchange_sleeve_refinements import author_record
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_preserve_intact_sleeve import side_bytes, tag
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative

from sewable.core.sleeve_record import unpack_sleeves


def run(a):
    plan = read(a.cohort / "protocol.json")
    mesh = read(a.mesh / "protocol.json")
    if mesh["plan"] != digest(a.cohort / "protocol.json"):
        raise ValueError("Different material study")
    n = mesh["rank"]
    item = plan["roster"][n - 1]
    if n != next(i for i, r in enumerate(plan["roster"], 1) if r["mask"] == "11"):
        raise ValueError("Unexpected design")
    sample = a.data.joinpath(*item["gid"].split("__"))
    sim = prepare_settings(a, sample)
    amounts = prepare_actions(a.data, item).declared
    act = prepare_actions(a.data, item, (1.0, amounts[1]))
    bounds, _, packet = author_record(a.data, item)
    q = unpack_sleeves(packet, bounds)
    base = act.candidate(q)
    guarded = deepcopy(base)
    for side in SIDES:
        if tag(side_bytes(act.incoming, side)) == tag(side_bytes(act.source, side)):
            for half in ("f", "b"):
                key = f"{side}_sleeve_{half}"
                guarded["pattern"]["panels"][key] = deepcopy(
                    act.incoming["pattern"]["panels"][key]
                )
    ledger = a.study / f"r{n:03}.csv"
    prior = {r["method"]: r for r in table(ledger) if r["arm"] == "left_erased"}
    refs = [store(a.out, sample.name, x) for x in (act.source, act.target)]
    routes = []
    for name, cut in (("regenerate", base), ("four_bit_tag", guarded)):
        edited = relative(cut, act.draft(q), act.draft(act.future(q)))
        for stage, doc, target, ref in zip(
            ("repair", "edit"),
            (cut, edited),
            (act.source, act.target),
            refs,
            strict=True,
        ):
            g = metric(doc, target)
            if (
                int(prior[name][stage]) != g["full"]
                or abs(float(prior[name][stage + "_mm"]) - g["sleeve_mm"]) > 1e-7
            ):
                raise ValueError("Cut diverged from localized CAD trial")
            path = store(a.out, sample.name, doc)
            routes.append(
                {
                    "rank": n,
                    "method": name,
                    "stage": stage,
                    "source_mask": "11",
                    "paper_pass": g["full"],
                    "paper_mm": g["sleeve_mm"],
                    "cut": path.parent.name,
                    "reference": ref.parent.name,
                }
            )
    atomic_table(a.out / "routes.csv", routes)
    record_json(
        a.out / "protocol.json",
        {
            "rank": n,
            "cohort": digest(a.cohort / "protocol.json"),
            "arm": "left_erased",
            "previous": digest(ledger),
            "material": digest(a.mesh / "scores.csv"),
            "cut_routes": digest(a.out / "routes.csv"),
            "settings": digest(a.config),
            "reference": digest(a.reference / "protocol.json"),
            "code": digest(Path(__file__)),
        },
    )
    if not a.prepare_only:
        simulate_routes(a, sample, sim, routes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "data",
        "cohort",
        "study",
        "mesh",
        "reference",
        "system",
        "body",
        "texture",
        "out",
    ):
        p.add_argument(k, type=lambda s: Path(s).resolve())
    p.add_argument("--prepare-only", action="store_true")
    run(p.parse_args())
