"""Measure a generic exact-panel archive on the same released/redrafted handoffs."""

import argparse
import json
import zlib
from copy import deepcopy
from pathlib import Path

from edit_matched_cap_intents import read
from exchange_blind_sleeves import prefix
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_preserve_intact_sleeve import side_bytes
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative

from sewable.core.sleeve_record import unpack_sleeves


def serialize(panels):
    return json.dumps(
        panels, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def dictionary(anchor):
    return serialize(anchor["pattern"]["panels"])[-32768:]


def send(doc, cfg, anchor):
    src = serialize(doc["pattern"]["panels"])
    encoder = zlib.compressobj(level=9, zdict=dictionary(anchor))
    wire = prefix(doc, cfg)[:2] + encoder.compress(src) + encoder.flush()
    return wire, 2 + len(zlib.compress(src, level=9))


def receive(wire, incoming, act, method):
    header = bytes((wire[0] & 63, wire[1]))
    q = unpack_sleeves(header, act.bounds)
    anchor = act.draft(q)
    panels = incoming["pattern"]["panels"]
    if method == "archive":
        decoder = zlib.decompressobj(zdict=dictionary(anchor))
        panels = json.loads(decoder.decompress(wire[2:]) + decoder.flush())
        if not decoder.eof or decoder.unused_data:
            raise ValueError("Incomplete panel archive")
    elif method == "template" or wire[0] & 128:
        panels = anchor["pattern"]["panels"]
    if panels.keys() != incoming["pattern"]["panels"].keys():
        raise ValueError("Changed input panel labels")
    cut = deepcopy(incoming)
    cut["pattern"]["panels"] = panels
    return cut, relative(cut, anchor, act.draft(act.future(q)))


def assess(data, item, rank):
    act = prepare_actions(data, item)
    native = act.draft(act.declared)
    sample = data.joinpath(*item["gid"].split("__"))
    cfg = load_yaml(sample / (sample.name + "_design_params.yaml"))["design"]
    pairs = {"release": act.source, "redraft": native}
    targets = {"release": act.target, "redraft": act.draft(act.future(act.declared))}
    rows = []
    for orig, doc in pairs.items():
        q = unpack_sleeves(prefix(doc, cfg)[:2], act.bounds)
        wire, absolute = send(doc, cfg, act.draft(q))
        marked = bytes((wire[0] | (128 if orig == "redraft" else 0), wire[1]))
        for receipt, incoming in pairs.items():
            intact = [
                s
                for s in ("left", "right")
                if side_bytes(incoming, s) == side_bytes(doc, s)
            ]
            for method, packet in (
                ("template", wire[:2]),
                ("version", marked),
                ("archive", wire),
            ):
                repaired, edited = receive(packet, incoming, act, method)
                if method == "archive" and serialize(
                    repaired["pattern"]["panels"]
                ) != serialize(doc["pattern"]["panels"]):
                    raise ValueError("Inexact panel archive")
                rp, ep = metric(repaired, doc), metric(edited, targets[orig])
                rows.append(
                    {
                        "rank": rank,
                        "source": orig,
                        "receipt": receipt,
                        "method": method,
                        "bytes": len(packet),
                        "absolute_bytes": absolute if method == "archive" else None,
                        "repair": rp["full"],
                        "edit": ep["full"],
                        "joint": int(rp["full"] and ep["full"]),
                        "repair_mm": rp["sleeve_mm"],
                        "edit_mm": ep["sleeve_mm"],
                        "other_edit_mm": ep["other_mm"],
                        "cap_edit_mm": ep["cap_mm"],
                        "lost_edit": ep["lost"],
                        "intact_sides": len(intact),
                        "intact_preserved": sum(
                            side_bytes(repaired, s) == side_bytes(doc, s)
                            for s in intact
                        ),
                    }
                )
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    if read(a.previous / "protocol.json")["cohort"] != digest(plan):
        raise ValueError("Incorrect native pair roster")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "previous": digest(a.previous / "scores.csv"),
            "code": digest(Path(__file__)),
            "two_byte_controls": "two seven-bit fullness settings; always redraft, or bit 7 flags a redraft source, otherwise copy incoming panels",
            "codec": "all native panels, exact canonical JSON + zlib level 9; dictionary from last 32 KiB of decoded-amount template; keep incoming stitches, edit at quantized fullness",
        },
    )
    rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        if item["mask"] == "11":
            dest = a.out / f"r{rank:03}.csv"
            if not dest.exists():
                atomic_table(dest, assess(a.data, item, rank))
            rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "previous", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
