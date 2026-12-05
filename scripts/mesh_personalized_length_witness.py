"""Follow a verified private-length collision through the native welded garment before draping."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from assemble_external_sleeve_mounts import centers
from diagnose_native_gather_drape import simulation_settings
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_personalized_length_collision import observation, observed_doc
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_personalized_ambiguous_edits import settings, truth
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_record import pack_length_update, unpack_length_update


def run(a):
    if scipy.__version__ != "1.14.1":
        raise ValueError("Use the registered source edition")
    plan = a.cohort / "protocol.json"
    prev = read(a.witness / "protocol.json")
    if (
        prev["cohort"] != digest(plan)
        or prev["stitch_list_order"] != "sorted complete oriented entries"
    ):
        raise ValueError("Different observation or cohort")
    failures = [
        r
        for r in table(a.witness / "scores.csv")
        if r["method"] == "witness_query" and r["queried"] == "1" and r["joint"] == "1"
    ]
    if not failures:
        raise ValueError("No successful certified length query")
    first = failures[0]
    rank = int(first["rank"])
    state = first["receipt"]
    side = first["side"]
    gid = read(plan)["roster"][rank - 1]["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    cfg = load_yaml(folder / (folder.name + "_design_params.yaml"))["design"]
    scale = simulation_settings(folder.parent / "dataset_properties_default_body.yaml")[
        "resolution_scale"
    ]
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "cohort": digest(plan),
            "witness": digest(a.witness / "scores.csv"),
            "selection": "first successful canonical-length conflict query in discovery order; conditional trace only",
            "rank": rank,
            "side": side,
            "receipt": state,
            "scale": scale,
            "endpoint": "per-panel rest center separation, with flat material triangle weights, after native welding; common canonical stitch and panel enumeration",
        },
    )
    ref = truth(gid, folder)
    chosen, accepted = observation(gid, folder, cfg, ref["cuts"][state], state, True)
    if len(accepted) < 2 or chosen is None:
        raise ValueError("Changed ambiguity")
    bounds = cfg["left"]["sleeve"]["length"]["range"]
    tick = unpack_length_update(pack_length_update(ref["private"], bounds), bounds)
    rows = []
    with TemporaryDirectory(dir=a.out) as temp:
        spec = Path(temp) / (folder.name + "_specification.json")
        for stage, key in (
            ("receipt", state),
            ("repair", side),
            ("edit", "edit_" + side),
        ):
            for method, value in (
                ("target", ref["private"]),
                ("fit", chosen),
                ("six_bits", tick),
            ):
                orig = draft_design(gid, folder, settings(cfg, key, value))
                doc = observed_doc(orig, True)
                doc["pattern"]["panel_order"] = sorted(doc["pattern"]["panels"])
                spec.write_text(json.dumps(doc))
                positions = centers(spec, scale)
                if method == "target":
                    target = positions
                for name, point in positions.items():
                    rows.append(
                        {
                            "rank": rank,
                            "side": side,
                            "receipt": state,
                            "stage": stage,
                            "method": method,
                            "panel": name,
                            "center_mm": float(np.linalg.norm(point - target[name])),
                        }
                    )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "witness", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
