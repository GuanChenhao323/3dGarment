"""Score the file-based sleeve editor where only the public inputs reach its process."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from test_ambiguous_native_handoff import SIDES, score
from test_personalized_ambiguous_edits import truth
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_record import pack_length_update


def run(a):
    plan = a.cohort / "protocol.json"
    entry = read(plan)["roster"][a.rank - 1]
    gid = entry["gid"]
    src = a.data.joinpath(*gid.split("__"))
    public = src / (src.name + "_design_params.yaml")
    if digest(public) != entry["design"]:
        raise ValueError("Changed template")
    driver = Path(__file__).with_name("edit_private_length_handoff.py").resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "driver": digest(driver),
            "code": digest(Path(__file__)),
            "cohort": digest(plan),
            "rank": a.rank,
            "receipt": a.receipt,
            "file_inputs": "public nominal YAML, named body YAML, one damaged native receipt; intended side on command line",
        },
    )
    if (a.out / "scores.csv").exists():
        return
    ref = truth(gid, src)
    bounds = load_yaml(public)["design"]["left"]["sleeve"]["length"]["range"]
    valid_reply = pack_length_update(ref["private"], bounds)
    rows = []
    with TemporaryDirectory(dir=a.out) as t:
        tmp = Path(t).resolve()
        body_dir = tmp / src.name
        body_dir.mkdir()
        body = body_dir / (src.name + "_body_measurements.yaml")
        body.symlink_to(src / body.name)
        template = tmp / "public.yaml"
        template.symlink_to(public)
        received = tmp / "received.json"
        received.write_text(json.dumps(ref["cuts"][a.receipt]))
        for side in SIDES:
            context = [sys.executable, str(driver), gid, template, body, received]
            result, request = tmp / "edited.json", tmp / "first.json"
            subprocess.run([*context, side, request], cwd=tmp, check=True)
            first = read(request)
            queried = first["status"] == "request_length"
            if queried:
                reply = tmp / "reply.bin"
                reply.write_bytes(valid_reply)
                flags = ["--request", request, "--reply", reply]
                # A stale request for the opposite action and an invalid byte both have to fail.
                other = next(s for s in SIDES if s != side)
                for wrong_side, payload, expected in (
                    (other, valid_reply, "different handoff"),
                    (side, b"\xff", "Invalid length update"),
                ):
                    reply.write_bytes(payload)
                    bad = subprocess.run(
                        [*context, wrong_side, result, *flags],
                        cwd=tmp,
                        capture_output=True,
                        check=False,
                    )
                    if bad.returncode == 0 or expected.encode() not in bad.stderr:
                        raise ValueError(
                            "Invalid reply or misbound command accepted unexpectedly"
                        )
                reply.write_bytes(valid_reply)
                subprocess.run([*context, side, result, *flags], cwd=tmp, check=True)
                packet = read(result)
                reply.unlink()
            else:
                packet = first
            if packet["status"] != "edited" or packet["used_reply"] != queried:
                raise ValueError("Unexpected receiver state")
            for key, target in (("repair", side), ("edit", "edit_" + side)):
                passed, flat, placed = score(packet[key], ref["cuts"][target])
                rows.append(
                    {
                        "rank": a.rank,
                        "receipt": a.receipt,
                        "inferred": first["evidence"]["receipt_state"],
                        "side": side,
                        "stage": key,
                        "reply_bytes": len(valid_reply) if queried else 0,
                        "flat_mm": flat,
                        "placed_mm": placed,
                        "pass": int(passed and placed is not None and placed <= 3),
                    }
                )
            for path in (request, result):
                path.unlink(missing_ok=True)
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "cohort", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--receipt", choices=("plain", "both"), required=True)
    run(p.parse_args())
