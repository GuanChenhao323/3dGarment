"""Replay all colliding length histories through a binary sender and isolated chronological receiver."""

import argparse
import json
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from apply_sleeve_record import encode, leaves
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_sleeve_material_repair import read as table
from test_binary_sleeve_receiver import receiver
from test_hidden_sleeve_length import solver_hash
from test_native_sleeve_placement_deltas import world_error
from test_published_single_gather_edits import atomic_table, metric
from test_sleeve_records_without_current_settings import mixed_receipt

from sewable.core.sleeve_record import unpack_length_update


def evaluate(a, n, row, item):
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    pp = folder / (folder.name + "_design_params.yaml")
    if digest(pp) != item["design"]:
        raise ValueError("Changed source")
    body = folder / (folder.name + "_body_measurements.yaml")
    d = load_yaml(pp)["design"]
    bounds = tuple(v["range"] for v in leaves(d))
    original = draft_design(gid, folder, d)
    packet = encode(original, d)
    v = float(row["history_length"])
    d["left"]["sleeve"]["length"]["v"] = v
    repaired = draft_design(gid, folder, d)

    def draft(qs):
        p = deepcopy(d)
        for leaf, q in zip(leaves(p), qs, strict=True):
            leaf["v"] = q
        return draft_design(gid, folder, p)

    edited = draft((1.0, 1.0))
    inc = draft(mixed_receipt(gid, bounds))
    if solver_hash(inc) != row["same_receipt_sha256"]:
        raise ValueError("Changed colliding receipt")
    with TemporaryDirectory(dir=Path.home() / "cache") as tmp:
        w = Path(tmp)
        current = w / "current.yaml"
        current.write_text(yaml.safe_dump({"design": d}))
        exe = Path(__file__).with_name("apply_sleeve_record.py").resolve()
        subprocess.run(
            [
                sys.executable,
                str(exe),
                "encode-left-length",
                str(current),
                str(w / "length.bin"),
            ],
            check=True,
        )
        wire = (w / "length.bin").read_bytes()
        if unpack_length_update(wire, d["left"]["sleeve"]["length"]["range"]) != float(
            row["decoded_length"]
        ):
            raise ValueError("Wire differs from registered quantizer")
        del d["left"]["sleeve"]["length"]["v"]
        for leaf in leaves(d):
            del leaf["v"]
        current.write_text(yaml.safe_dump({"design": d}))
        (w / "input.json").write_text(json.dumps(inc))
        (w / "record.bin").write_bytes(packet)
        shutil.copyfile(body, w / "body.yaml")
        opened, body_read = receiver(
            w,
            gid,
            a.protected,
            measure_current=True,
            update_panel_origins=True,
            length_update=True,
            remove_gathers=True,
        )
        docs = [read(w / "outputs" / name) for name in ("repaired.json", "edited.json")]
    targets = (repaired, edited)
    grades = [metric(x, y) for x, y in zip(docs, targets, strict=True)]
    errors = [world_error(x, y) for x, y in zip(docs, targets, strict=True)]
    return {
        "rank": n,
        "history_length": v,
        "source_wire_bytes": len(packet),
        "length_update_bytes": len(wire),
        "length_byte": wire.hex(),
        "opened_paths": opened,
        "body_read": int(body_read),
        "protected_reads": 0,
        "repair_pass": grades[0]["full"],
        "plain_pass": grades[1]["full"],
        "repair_world_mm": errors[0],
        "plain_world_mm": errors[1],
        "plain_sleeve_mm": grades[1]["sleeve_mm"],
        "plain_other_mm": grades[1]["other_mm"],
        "joint": int(
            all(g["full"] for g in grades)
            and all(x is not None and x <= 3 for x in errors)
        ),
    }


def run(a):
    a.out.mkdir(parents=True, exist_ok=True)
    p = a.study / "protocol.json"
    if read(a.bits / "protocol.json")["study"] != digest(p):
        raise ValueError("Different study")
    a.protected = [a.protected_data.resolve(), a.protected_outputs.resolve()]
    if not a.data.resolve().is_relative_to(
        a.protected[0]
    ) or not a.bits.resolve().is_relative_to(a.protected[1]):
        raise ValueError("Wrong protection roots")
    cases = [x for x in table(a.bits / "scores.csv") if x["method"] == "length_6bit"]
    record_json(
        a.out / "protocol.json",
        {
            "study": digest(p),
            "bits": digest(a.bits / "scores.csv"),
            "script": digest(Path(__file__)),
            "receiver": digest(Path(__file__).with_name("apply_sleeve_record.py")),
            "codec": digest(
                Path(__file__).resolve().parents[1] / "sewable/core/sleeve_record.py"
            ),
        },
    )
    rows = []
    for i, row in enumerate(cases[:1] if a.first else cases, 1):
        dest = a.out / f"r{i:03}.csv"
        n = int(row["rank"])
        if not dest.exists():
            atomic_table(dest, [evaluate(a, n, row, read(p)["roster"][n - 1])])
        rows.extend(table(dest))
    if not a.first:
        atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "study", "bits", "protected_data", "protected_outputs", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--first", action="store_true")
    run(p.parse_args())
