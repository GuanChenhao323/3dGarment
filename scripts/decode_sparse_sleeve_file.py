"""Repair and edit from a two-bit source mask and a measured anonymous receipt."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import scipy
from decode_native_six_bit_file import receipt_hash
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from infer_received_sleeve_length import ruler_length
from localize_sleeve_damage import digest
from test_sparse_sleeve_intent_marks import MASKS, targets


def execute(manifest, body, receipt, record):
    if (
        manifest["format"] != "sleeve-mask-ruler-v1"
        or scipy.__version__ != manifest["edition"]
    ):
        raise ValueError("Unexpected receiver format or source edition")
    if (
        digest(body) != manifest["body_sha256"]
        or receipt_hash(receipt) != manifest["receipt_sha256"]
    ):
        raise ValueError("Different body or receipt")
    if len(record) != 1 or record[0] > 3:
        raise ValueError("Expected two mask bits with zero padding")
    cfg = manifest["design"]
    if any(
        "v" in slot
        for slot in (
            cfg["left"]["sleeve"]["length"],
            cfg["left"]["sleeve"]["connect_ruffle"],
            cfg["sleeve"]["connect_ruffle"],
        )
    ):
        raise ValueError("Public shape contains a protected sleeve setting")
    length = ruler_length(receipt, cfg, body)
    result = {"length": length, "repair": None, "edit": None}
    if length is not None:
        for edit, stage in ((False, "repair"), (True, "edit")):
            result[stage] = draft_design(
                manifest["gid"],
                body.parent,
                targets(cfg, MASKS[record[0]], length, edit),
                body_file=body,
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "body", "receipt", "message", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    if a.out.resolve() in {
        f.resolve() for f in (a.manifest, a.body, a.receipt, a.message)
    }:
        p.error("Choose a separate output file")
    result = execute(read(a.manifest), a.body, read(a.receipt), a.message.read_bytes())
    with TemporaryDirectory(dir=a.out.parent) as tmp:
        path = Path(tmp) / "result.json"
        path.write_text(json.dumps(result, allow_nan=False))
        path.replace(a.out)
