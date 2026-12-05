"""Compare an unedited cut and a transferred edit with an executable older-edition target."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from assemble_missed_mixed_gather import inspect_cut, prepare_settings, store
from audit_published_hem_body_contacts import native_avatar
from audit_published_sleeve_substitutions import NAMES
from drape_transverse_sleeve_repair import read_tracks
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from score_released_routed_seams import curve_distance
from summarize_mixed_export_edits import read as table
from test_published_single_gather_edits import atomic_table, metric
from test_subdivision_sleeve_edits import chains, morph
from test_versioned_native_programs import render

from sewable.core.pattern import load_garmentcode


def cap_roles(doc):
    pattern = load_garmentcode(doc)
    roles = {}
    for name in sorted(NAMES):
        panel, ids = chains(pattern, name)[:2]
        roles[name] = [
            (name, len(panel.edges) - 1 - i if panel.meta.get("reversed") else i)
            for i in ids
        ]
    return roles


def all_caps(doc, final_mesh, resolution, tmp):
    parts = cap_roles(doc)
    targets = {edge: edge for seq in parts.values() for edge in seq}
    tracks = read_tracks(doc, final_mesh, resolution, tmp, targets)
    return {panel: {e: tracks[e] for e in seq} for panel, seq in parts.items()}


def prepare(a, gid, sample, rank):
    if (
        digest(sample / (sample.name + "_design_params.yaml"))
        != read(a.cohort / "protocol.json")["roster"][rank - 1]["design"]
    ):
        raise ValueError("Changed source program")
    current = render(gid, sample)
    with TemporaryDirectory(dir=a.out) as tmp:
        dest = Path(tmp) / "old.json"
        subprocess.run(
            [
                sys.executable,
                Path(__file__).with_name("test_versioned_native_programs.py"),
                "render",
                gid,
                sample,
                dest,
            ],
            env={
                **os.environ,
                "PYTHONPATH": str(a.overlay) + os.pathsep + os.environ["PYTHONPATH"],
            },
            check=True,
        )
        older = read(dest)
    if (current["scipy"], older["scipy"]) != ("1.15.3", "1.14.1") or current[
        "numpy"
    ] != older["numpy"]:
        raise ValueError("Wrong executable editions")
    base, target = older["exact_repair"], older["exact_edit"]
    arc, status, _ = morph(base, current["exact_repair"], current["exact_edit"], "arc")
    if (
        status != "ok"
        or cap_roles(base) != cap_roles(target)
        or cap_roles(arc) != cap_roles(target)
    ):
        raise ValueError("Changed material correspondence")
    rows = {
        r["method"]: r
        for r in table(a.arc / "scores.csv")
        if int(r["rank"]) == rank
        and r["source"] == "other"
        and r["donor"] == current["scipy"]
    }
    # Native program output can omit explicit panel enumeration. Freeze one order
    # for all three meshes so the integration sees the same panel ordering.
    panel_order = sorted(target["pattern"]["panels"])
    routes = []
    for name, cut in (("target", target), ("keep", base), ("arc", arc)):
        if set(cut["pattern"]["panels"]) != set(panel_order):
            raise ValueError("Changed native panel set")
        cut["pattern"]["panel_order"] = panel_order
        grade = metric(cut, target)
        if (
            name != "target"
            and abs(grade["sleeve_mm"] - float(rows[name]["sleeve_mm"])) > 1e-6
        ):
            raise ValueError("Changed registered flat edit")
        routes.append(
            {
                "method": name,
                "cut": store(a.out, sample.name, cut).parent.name,
                "sleeve_mm": grade["sleeve_mm"],
                "segments": sum(map(len, cap_roles(cut).values())),
            }
        )
    atomic_table(a.out / "routes.csv", routes)


def run(a):
    plan = a.cohort / "protocol.json"
    if read(a.bounds / "protocol.json")["source"] != digest(plan) or read(
        a.arc / "protocol.json"
    )["cohort"] != digest(plan):
        raise ValueError("Different source cohorts")
    rank = min(
        int(r["rank"])
        for r in table(a.bounds / "scores.csv")
        if r["stage"] == "edit" and r["same_topology"] == "0"
    )
    gid = read(plan)["roster"][rank - 1]["gid"]
    sample = a.data.joinpath(*gid.split("__"))
    sim = prepare_settings(a, sample)
    if not (a.out / "protocol.json").exists():
        prepare(a, gid, sample, rank)
    record_json(
        a.out / "protocol.json",
        {
            "rank": rank,
            "selection": "first different edit topology, independent of arc scores",
            "cohort": digest(plan),
            "bounds": digest(a.bounds / "scores.csv"),
            "arc": digest(a.arc / "scores.csv"),
            "code": digest(Path(__file__)),
            "solver": digest(sim),
            "config": digest(a.config),
            "flat_routes": digest(a.out / "routes.csv"),
            "metric": "symmetric mean distance for every sleeve-to-torso edge, only on clean pairs",
        },
    )
    if a.prepare_only:
        return
    body = native_avatar(a.body)
    rows, scores = [], []
    for route in table(a.out / "routes.csv"):
        path = a.out / "cuts" / route["cut"] / (sample.name + "_specification.json")
        tracks, quality = inspect_cut(path, a, sim, body, reader=all_caps)
        rows.append(dict(method=route["method"], **quality))
        atomic_table(a.out / "assemblies.csv", rows)
        if route["method"] == "target":
            reference, ref_ok = tracks, quality["valid"]
            continue
        if ref_ok and quality["valid"]:
            for panel, seq in reference.items():
                if set(seq) != set(tracks[panel]):
                    raise ValueError("Incomplete correspondence on sleeve cap")
                for edge in seq:
                    scores.append(
                        {
                            "method": route["method"],
                            "panel": panel,
                            "raw_edge": edge[1],
                            "mean_mm": curve_distance(seq[edge], tracks[panel][edge]),
                        }
                    )
            atomic_table(a.out / "cap_segments.csv", scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "data",
        "cohort",
        "bounds",
        "arc",
        "overlay",
        "reference",
        "system",
        "body",
        "texture",
        "out",
    ):
        parser.add_argument(key, type=lambda v: Path(v).resolve())
    parser.add_argument("--prepare-only", action="store_true")
    run(parser.parse_args())
