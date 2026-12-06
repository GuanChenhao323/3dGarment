"""Independently assemble the measurement-based repair on the registered transfer failure."""

import argparse
from pathlib import Path

import scipy
from assemble_external_arc_edit import all_caps
from assemble_missed_mixed_gather import inspect_cut, prepare_settings, store
from audit_published_hem_body_contacts import native_avatar
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_personalized_length_collision import observed_doc
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import score
from test_joint_native_handoff import EDITIONS
from test_personalized_ambiguous_edits import settings
from test_published_single_gather_edits import atomic_table
from trace_transferred_length_drape import select
from trace_welded_sleeve_joins import compare, curves


def normalized(doc):
    result = observed_doc(doc, True)
    result["pattern"]["panel_order"] = sorted(result["pattern"]["panels"])
    result.setdefault("parameters", {})
    result.setdefault("parameter_order", [])
    return result


def target(a):
    plan = read(a.assembly / "protocol.json")
    if (
        digest(a.assembly / "routes.csv") != plan["routes"]
        or digest(a.assembly / "release_config.yaml") != plan["settings"]
    ):
        raise ValueError("Cold reference changed")
    (row,) = [
        r
        for r in table(a.assembly / "routes.csv")
        if r["method"] == "target" and r["stage"] == "edit"
    ]
    (quality,) = [
        r for r in table(a.assembly / "assemblies.csv") if r["method"] == "target"
    ]
    if (
        quality["cut"] != row["cut"]
        or quality["valid"] != "1"
        or any(
            quality[k] != "0"
            for k in ("cloth_pairs", "avatar_pairs", "inside_vertices")
        )
    ):
        raise ValueError("Reference did not pass the cold contact checks")
    (spec,) = (a.assembly / "cuts" / row["cut"]).glob("*_specification.json")
    return spec, plan


def prepare(a):
    spec, base = target(a)
    case, _ = select(a.transfer)
    plan = a.cohort / "protocol.json"
    scores = a.measured / "scores.csv"
    met = read(a.measured / "protocol.json")
    if (
        base["transfer"] != digest(a.transfer / "scores.csv")
        or met["cohort"] != digest(plan)
        or met["rank"] != 1
        or scipy.__version__ != EDITIONS[int(case["edition"])]
    ):
        raise ValueError("Changed source case or drafting edition")
    (row,) = [
        r
        for r in table(scores)
        if r["method"] == "proportional"
        and all(r[k] == case[k] for k in ("edition", "stratum", "side", "length"))
    ]
    item = read(plan)["roster"][0]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    design = folder / (folder.name + "_design_params.yaml")
    if digest(design) != item["design"]:
        raise ValueError("Changed garment template")
    cfg = load_yaml(design)["design"]
    state = "edit_" + row["side"]
    truth = draft_design(gid, folder, settings(cfg, state, float(row["length"])))
    if normalized(truth) != read(spec):
        raise ValueError(
            "Regenerated target differs from the accepted physical reference"
        )
    candidate = draft_design(
        gid, folder, settings(cfg, state, float(row["decoded_length"]))
    )
    ok, flat, placed = score(candidate, truth)
    if not ok or placed is None or abs(placed - float(row["edit_mm"])) > 1e-7:
        raise ValueError("Prior paper score changed")
    path = store(a.out, folder.name, normalized(candidate))
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "gid": gid,
            "scores": digest(scores),
            "selected": "previously registered largest transfer edit, proportional intact-seam measurement",
            "target": spec.parent.name,
            "candidate": path.parent.name,
            "base_protocol": digest(a.assembly / "protocol.json"),
            "flat_mm": flat,
            "placed_mm": placed,
            "resolution": load_yaml(a.assembly / "release_config.yaml")["sim"][
                "config"
            ]["resolution_scale"],
        },
    )
    res = read(a.out / "protocol.json")["resolution"]
    rows = list(
        compare(
            curves(spec, res, False), curves(path, res, False), "welded", "measured6"
        )
    )
    atomic_table(a.out / "welded.csv", rows)


def settle(a):
    spec, base = target(a)
    frozen = read(a.out / "protocol.json")
    if (
        frozen["base_protocol"] != digest(a.assembly / "protocol.json")
        or spec.parent.name != frozen["target"]
        or frozen["code"] != digest(Path(__file__))
    ):
        raise ValueError("Measured candidate protocol changed")
    folder = a.data.joinpath(*frozen["gid"].split("__"))
    path = a.out / "cuts" / frozen["candidate"] / (folder.name + "_specification.json")
    sim = prepare_settings(a, folder)
    if digest(a.config) != base["settings"]:
        raise ValueError("Different cold simulation settings")
    # Reuse a byte-identical baseline solve, including a failed solve.
    existing = [
        r for r in table(a.assembly / "assemblies.csv") if r["cut"] == path.parent.name
    ]
    if existing:
        q = existing[0].copy()
        (final_spec,) = (a.assembly / "cuts" / q["cut"]).glob("*_specification.json")
        if read(path) != read(final_spec):
            raise ValueError("Mismatched cached cut")
        q.pop("method")
    else:
        _, q = inspect_cut(path, a, sim, native_avatar(a.body), reader=all_caps)
        final_spec = path
    atomic_table(a.out / "quality.csv", [{"method": "measured6", **q}])
    if str(q["valid"]) == "1":
        rows = list(
            compare(
                curves(spec, a.resolution, True),
                curves(final_spec, a.resolution, True),
                "settled",
                "measured6",
            )
        )
        atomic_table(a.out / "settled.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    for name in ("data", "cohort", "transfer", "measured", "assembly", "out"):
        prep.add_argument(name, type=lambda s: Path(s).resolve())
    sim = sub.add_parser("settle")
    for name in ("data", "assembly", "reference", "system", "body", "texture", "out"):
        sim.add_argument(name, type=lambda s: Path(s).resolve())
    a = parser.parse_args()
    if a.action == "prepare":
        prepare(a)
    else:
        settle(a)
