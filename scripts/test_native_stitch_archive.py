"""Ablate exact stitch transfer with identical source panels on topology-changing native receipts."""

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
from test_native_panel_archive import dictionary, send, serialize
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative, valid_stitch_addresses

from sewable.core.sleeve_record import unpack_sleeves


def encode(doc, anchor, panels):
    actual = doc["pattern"]["stitches"]
    base = anchor["pattern"]["stitches"]
    raw = serialize(actual)
    codec = zlib.compressobj(level=9, zdict=serialize(base)[-32768:])
    # A missing second stream denotes the template's exact ordered stitch list.
    return panels + (codec.compress(raw) + codec.flush() if actual != base else b"")


def receive(wire, inc, act, topology):
    q = unpack_sleeves(wire[:2], act.bounds)
    anchor = act.draft(q)
    reader = zlib.decompressobj(zdict=dictionary(anchor))
    result = deepcopy(inc)
    result["pattern"]["panels"] = json.loads(
        reader.decompress(wire[2:]) + reader.flush()
    )
    if not reader.eof:
        raise ValueError("Incomplete panel archive")
    suffix = reader.unused_data
    base = anchor["pattern"]["stitches"]
    if topology == "source":
        edges = base
        if suffix:
            dec = zlib.decompressobj(zdict=serialize(base)[-32768:])
            edges = json.loads(dec.decompress(suffix) + dec.flush())
            if not dec.eof or dec.unused_data:
                raise ValueError("Invalid stitch stream")
        result["pattern"]["stitches"] = edges
    elif topology == "template":
        result["pattern"]["stitches"] = base
    return result, relative(result, anchor, act.draft(act.future(q)))


def run(a):
    plan = a.cohort / "protocol.json"
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "cohort": digest(plan),
            "scope": "exact authored panels with received, template, or transmitted ordered and oriented stitch list; independently score repair, valid addresses, edit output and edit reference",
        },
    )
    rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        if item["mask"] != "11":
            continue
        dest = a.out / f"r{rank:03}.csv"
        if dest.exists():
            rows.extend(table(dest))
            continue
        act = prepare_actions(a.data, item)
        sample = a.data.joinpath(*item["gid"].split("__"))
        design = load_yaml(sample / (sample.name + "_design_params.yaml"))["design"]
        docs = {"release": act.source, "redraft": act.draft(act.declared)}
        goals = {"release": act.target, "redraft": act.draft(act.future(act.declared))}
        part = []
        for src, doc in docs.items():
            q = unpack_sleeves(prefix(doc, design)[:2], act.bounds)
            anchor = act.draft(q)
            base, _ = send(doc, design, anchor)
            with_stitches = encode(doc, anchor, base)
            for rec, inc in docs.items():
                for mode in ("received", "template", "source"):
                    packet = with_stitches if mode == "source" else base
                    cut, edited = receive(packet, inc, act, mode)
                    if mode == "source" and (
                        cut["pattern"]["stitches"] != doc["pattern"]["stitches"]
                        or cut["pattern"]["panels"] != doc["pattern"]["panels"]
                    ):
                        raise ValueError("Inexact authored pattern")
                    rp, ep = metric(cut, doc), metric(edited, goals[src])
                    part.append(
                        {
                            "rank": rank,
                            "source": src,
                            "receipt": rec,
                            "method": mode,
                            "bytes": len(packet),
                            "stitch_bytes": len(packet) - len(base),
                            "valid_addresses": int(valid_stitch_addresses(cut)),
                            "repair": rp["full"],
                            "edit_output": int(edited is not None),
                            "edit_reference": int(goals[src] is not None),
                            "edit": ep["full"],
                            "joint": int(rp["full"] and ep["full"]),
                            "repair_status": rp["status"],
                            "edit_status": ep["status"],
                        }
                    )
        atomic_table(dest, part)
        rows.extend(part)
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
