"""Execute a public six-bit sleeve codebook against its bound body and incoming paper."""

import argparse
import hashlib
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import scipy
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from probe_personalized_length_collision import canonical, observed_doc
from test_branch_native_budget import codec
from test_joint_native_handoff import EDITIONS
from test_personalized_ambiguous_edits import settings


def receipt_hash(doc):
    value = canonical(observed_doc(doc, True)).encode()
    return hashlib.sha256(value).hexdigest()


def execute(manifest, body, receipt, message):
    if len(message) != 1 or message[0] >= 64:
        raise ValueError("Expected one six-bit record with zero padding")
    edition, label = divmod(message[0], 32)
    if scipy.__version__ != EDITIONS[edition]:
        raise ValueError("Run in the source edition selected by the record")
    if (
        manifest["format"] != "joint-native-six-v1"
        or digest(body) != manifest["body_sha256"]
        or receipt_hash(receipt) != manifest["receipt_sha256"]
    ):
        raise ValueError("Unmatched public calibration, body or received paper")
    lo, hi = manifest["interval"]
    split = manifest["split"][edition]
    if not all(isfinite(v) for v in (lo, hi, split)) or not lo < split < hi:
        raise ValueError("Invalid public calibration interval")
    side, length = codec("joint6", (lo, hi), split)[label]
    result = {"edition": edition, "side": side, "decoded_length": length}
    for stage, state in (("repair", side), ("edit", "edit_" + side)):
        result[stage] = draft_design(
            manifest["gid"],
            body.parent,
            settings(manifest["design"], state, length),
            body_file=body,
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest", "body", "receipt", "record", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    if a.output.resolve() in {
        f.resolve() for f in (a.manifest, a.body, a.receipt, a.record)
    }:
        p.error("The output must be separate from all inputs")
    result = execute(read(a.manifest), a.body, read(a.receipt), a.record.read_bytes())
    with TemporaryDirectory(dir=a.output.parent) as tmp:
        path = Path(tmp) / "cuts.json"
        path.write_text(json.dumps(result, allow_nan=False))
        path.replace(a.output)
