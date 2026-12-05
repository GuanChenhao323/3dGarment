"""Repair and edit native sleeve files, requesting one source length byte when needed."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import scipy
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from probe_personalized_length_collision import observation, query_witness
from refine_native_length_witness import extend_compatible, predict_state
from register_paired_sleeve_bodies import load_yaml
from test_ambiguous_native_handoff import SIDES
from test_personalized_ambiguous_edits import settings

from sewable.core.sleeve_record import unpack_length_update


def handoff(a):
    if scipy.__version__ != "1.14.1":
        raise ValueError("Use the registered source edition (SciPy 1.14.1)")
    folder = a.body.parent
    sid = a.gid.split("__")[-1]
    if folder.name != sid or a.body.name != sid + "_body_measurements.yaml":
        raise ValueError("Body file must belong to the named garment")
    cfg = load_yaml(a.template)["design"]
    context = {
        "version": 1,
        "garment": a.gid,
        "source_scipy": scipy.__version__,
        "side": a.side,
        "template": digest(a.template),
        "body": digest(a.body),
        "receipt": digest(a.receipt),
    }
    if a.request is not None:
        request = read(a.request)
        if (
            request.get("status") != "request_length"
            or request.get("context") != context
        ):
            raise ValueError("Length request belongs to a different handoff")
        value = unpack_length_update(
            a.reply.read_bytes(), cfg["left"]["sleeve"]["length"]["range"]
        )
        report = request["evidence"]
    else:
        receipt = read(a.receipt)
        state = predict_state(a.gid, folder, cfg, receipt)
        value, sparse = observation(a.gid, folder, cfg, receipt, state, True)
        matches, probes = extend_compatible(a.gid, folder, cfg, receipt, state, sparse)
        peak, low, high, rsep, esep, topology = query_witness(
            a.gid, folder, cfg, matches, a.side
        )
        report = {
            "receipt_state": state,
            "compatible_lengths": matches,
            "extra_drafts": probes,
            "extremes": [low, high],
            "target_topology_differs": topology,
            "repair_gap_mm": rsep,
            "edit_gap_mm": esep,
            "missing_fit": value is None,
        }
        if peak > 6 or value is None:
            return {"status": "request_length", "context": context, "evidence": report}
    return {
        "status": "edited",
        "context": context,
        "evidence": report,
        "used_reply": a.reply is not None,
        "repair": draft_design(a.gid, folder, settings(cfg, a.side, value)),
        "edit": draft_design(a.gid, folder, settings(cfg, "edit_" + a.side, value)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gid")
    for name in ("template", "body", "receipt"):
        p.add_argument(name, type=Path)
    p.add_argument("side", choices=SIDES)
    p.add_argument("output", type=Path)
    p.add_argument("--request", type=Path)
    p.add_argument(
        "--reply", type=Path, help="One native six-bit length byte from the source"
    )
    a = p.parse_args()
    if (a.request is None) != (a.reply is None):
        p.error("Supply both the saved request and the source reply")
    inputs = [a.template, a.body, a.receipt]
    if a.request is not None:
        inputs.extend([a.request, a.reply])
    if a.output.resolve() in {v.resolve() for v in inputs}:
        p.error("Output must be separate from the inputs")
    packet = handoff(a)
    with TemporaryDirectory(dir=a.output.parent) as tmp:
        result = Path(tmp) / "result.json"
        result.write_text(json.dumps(packet, allow_nan=False), encoding="utf-8")
        result.replace(a.output)


if __name__ == "__main__":
    main()
