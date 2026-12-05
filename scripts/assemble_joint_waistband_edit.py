"""Trace an independent waistband modification through packed sleeve editing and assembly."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from assemble_external_arc_edit import all_caps
from assemble_external_sleeve_mounts import centers
from assemble_missed_mixed_gather import inspect_cut, prepare_settings, store
from audit_published_hem_body_contacts import native_avatar
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_personalized_length_collision import observed_doc
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import score
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_record import pack_unilateral_edit


def cuts(a, gid, folder):
    public = folder / (folder.name + "_design_params.yaml")
    cfg = load_yaml(public)["design"]
    if (
        cfg["meta"]["bottom"]["v"] != "PencilSkirt"
        or cfg["meta"]["wb"]["v"] != "FittedWB"
    ):
        raise ValueError("Registered skirt and waistband changed")
    with TemporaryDirectory(dir=a.out) as directory:
        tmp = Path(directory)
        body = folder / (folder.name + "_body_measurements.yaml")
        author = Path(__file__).with_name("replay_joint_waistband_edit.py")
        native = []
        for version, edition in enumerate(("1.15.3", "1.14.1")):
            dest = tmp / "author.json"
            env = os.environ.copy()
            if version:
                env["PYTHONPATH"] = str(a.overlay) + os.pathsep + env["PYTHONPATH"]
            subprocess.run(
                [sys.executable, author, "author", gid, folder, dest],
                env=env,
                check=True,
            )
            frozen = read(dest)
            if frozen["edition"] != edition:
                raise ValueError("Wrong source edition")
            native.append(frozen)
        true = native[1]
        message = tmp / "wire.bin"
        message.write_bytes(
            pack_unilateral_edit(
                "right", 1, true["length"], cfg["left"]["sleeve"]["length"]["range"]
            )
        )
        receipt = tmp / "receipt.json"
        receipt.write_text(json.dumps(native[0]["cuts"]["both"]))
        methods = {
            "target": {
                "repair": true["cuts"]["right"],
                "edit": true["cuts"]["edit_right"],
            }
        }
        modes = (
            ("measure", "component")
            if a.component_control
            else ("nominal", "copy", "measure")
        )
        for mode in modes:
            dest = tmp / "cut.json"
            subprocess.run(
                [
                    sys.executable,
                    Path(__file__).with_name("apply_joint_native_record.py"),
                    gid,
                    public,
                    body,
                    receipt,
                    message,
                    dest,
                    "--older-overlay",
                    a.overlay,
                    "--waistband",
                    mode,
                ],
                check=True,
            )
            methods[mode] = read(dest)
        rows = []
        for stage in ("repair", "edit"):
            for name, packet in methods.items():
                doc = observed_doc(packet[stage], True)
                doc["pattern"]["panel_order"] = sorted(doc["pattern"]["panels"])
                cut = store(a.out, folder.name, doc)
                passed, _, mm = score(doc, methods["target"][stage])
                rows.append(
                    {
                        "stage": stage,
                        "method": name,
                        "cut": cut.parent.name,
                        "paper_pass": int(passed),
                        "placed_mm": mm,
                    }
                )
        atomic_table(a.out / "routes.csv", rows)


def run(a):
    plan = a.cohort / "protocol.json"
    item = read(plan)["roster"][1]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    if digest(folder / (folder.name + "_design_params.yaml")) != item["design"]:
        raise ValueError("Changed registered design")
    sim = prepare_settings(a, folder)
    if not (a.out / "routes.csv").exists():
        cuts(a, gid, folder)
    routes = table(a.out / "routes.csv")
    if ("component" in {r["method"] for r in routes}) != a.component_control:
        raise ValueError("Use a separate result directory for the component control")
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "cohort": digest(plan),
            "settings": digest(a.config),
            "routes": digest(a.out / "routes.csv"),
            "selection": "initial rank 2, independent lower draw, incoming 1.15.3 both, source 1.14.1 right; fitted waistband with attached pencil skirt",
            "cold": "follow-up edit only; require contact-valid target before other cold solves",
        },
    )

    def path(r):
        return a.out / "cuts" / r["cut"] / (folder.name + "_specification.json")

    def report(rows, final):
        reference = {}
        scores = []
        for r in rows:
            pos = centers(path(r), a.resolution, final)
            if r["method"] == "target":
                reference = pos
            for panel, point in pos.items():
                scores.append(
                    {
                        "stage": r["stage"],
                        "method": r["method"],
                        "panel": panel,
                        "center_mm": float(np.linalg.norm(point - reference[panel])),
                    }
                )
        atomic_table(a.out / ("settled.csv" if final else "welded.csv"), scores)

    if not (a.out / "welded.csv").exists():
        report(routes, False)
    if a.prepare_only:
        return
    avatar = native_avatar(a.body)
    quality, accepted = [], []
    for r in (r for r in routes if r["stage"] == "edit"):
        _, row = inspect_cut(path(r), a, sim, avatar, reader=all_caps)
        quality.append({"method": r["method"], **row})
        atomic_table(a.out / "assemblies.csv", quality)
        if row["valid"]:
            accepted.append(r)
        elif r["method"] == "target":
            return
    report(accepted, True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "data",
        "cohort",
        "overlay",
        "reference",
        "system",
        "body",
        "texture",
        "out",
    ):
        p.add_argument(name, type=lambda v: Path(v).resolve())
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--component-control", action="store_true")
    run(p.parse_args())
