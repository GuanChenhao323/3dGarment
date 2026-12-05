"""Change one source factor at a time through the identical repair-and-edit path."""

import argparse
from pathlib import Path

from assemble_missed_mixed_gather import inspect_cut, store
from audit_published_hem_body_contacts import native_avatar
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from query_mixed_export_disagreements import edited_pair
from register_paired_sleeve_bodies import load_yaml
from summarize_cold_sleeve_routes import panel_contacts
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table, metric

from sewable.core.sleeve_record import pack_sleeves, unpack_sleeves


def run(a):
    protocol = read(a.assembly / "protocol.json")
    archive = read(a.reference / "protocol.json")
    sim = Path(__file__).with_name("simulate_garmentcode_control.py").resolve()
    a.config = a.assembly / "release_config.yaml"
    if (
        digest(a.cohort / "protocol.json") != protocol["cohort"]
        or digest(a.reference / "protocol.json") != protocol["reference"]
        or digest(a.assembly / "routes.csv") != protocol["cut_routes"]
        or digest(a.config) != protocol["settings"]
        or digest(sim) != archive["solver"]
        or digest(a.texture) != archive["texture"]
        or digest(a.body) != archive["body"]
        or digest(
            a.system
            / read(a.system / "system.json")["bodies_default_path"]
            / "mean_all.obj"
        )
        != archive["body"]
    ):
        raise ValueError("Unmatched assembly settings or source cohort")
    a.resolution = load_yaml(a.config)["sim"]["config"]["resolution_scale"]
    rank = protocol["rank"]
    item = read(a.cohort / "protocol.json")["roster"][rank - 1]
    sid = item["gid"].split("__")[-1]
    (deployed,) = [
        r
        for r in table(a.assembly / "routes.csv")
        if r["stage"] == "edit" and r["method"] == "declared_parameters_7"
    ]
    actions = prepare_actions(a.data, item, (1.0, 1.0))
    truth = actions.declared
    approx = unpack_sleeves(
        pack_sleeves(item["mask"], truth, actions.bounds, bilateral_bits=7),
        actions.bounds,
    )
    target = store(a.assembly, sid, actions.target)
    if target.parent.name != deployed["reference"]:
        raise ValueError("Different exact edited target")
    interventions = [("target", truth, actions.target)]
    for name, pair in (
        ("both_rounded", approx),
        ("exact_round_trip", truth),
        ("left_rounded", (approx[0], truth[1])),
        ("right_rounded", (truth[0], approx[1])),
    ):
        _, edited = edited_pair(actions, pair)
        interventions.append((name, pair, edited))
    runs = []
    for name, pair, doc in interventions:
        cut = store(a.assembly, sid, doc)
        score = metric(doc, actions.target)
        if name == "both_rounded" and cut.parent.name != deployed["cut"]:
            raise ValueError("Deployed edit changed")
        panels = doc["pattern"]["panels"]
        changed = [
            k for k, v in actions.target["pattern"]["panels"].items() if panels[k] != v
        ]
        runs.append(
            {
                "rank": rank,
                "method": name,
                "cut": cut.parent.name,
                "left_q": pair[0],
                "right_q": pair[1],
                "changed_panels": " ".join(sorted(changed)),
                "paper_mm": score["sleeve_mm"],
                "paper_pass": score["full"],
            }
        )
    out = a.assembly / "rounding_controls"
    out.mkdir(exist_ok=True)
    a.out = out
    record_json(
        out / "protocol.json",
        {
            "assembly": digest(a.assembly / "protocol.json"),
            "code": digest(Path(__file__)),
            "runs": runs,
        },
    )
    body = native_avatar(a.body)
    rows = []
    for run in runs:
        path = a.assembly / "cuts" / run["cut"] / (sid + "_specification.json")
        _, quality = inspect_cut(path, a, sim, body)
        row = dict(
            **run,
            **{k: v for k, v in quality.items() if k != "cut"},
            particles=None,
            cloth_by_panel=None,
        )
        if quality["completed"]:
            report = read(path.parent / "0/drape.json")
            row["particles"] = report["particles"]
            row["cloth_by_panel"] = panel_contacts(
                Path(report["final_mesh"]),
                read(path.parent / "0/registered.json"),
                quality["cloth_pairs"],
            )
        rows.append(row)
        atomic_table(out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "data",
        "cohort",
        "assembly",
        "reference",
        "system",
        "body",
        "texture",
    ):
        p.add_argument(name, type=Path)
    run(p.parse_args())
