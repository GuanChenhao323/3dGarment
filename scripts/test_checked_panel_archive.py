"""Choose the smallest tested panel supplement that passes the sender's native repair and edit."""

import argparse
import hashlib
import json
import zlib
from copy import deepcopy
from pathlib import Path

from diagnose_native_cap_handoff import SLEEVES
from edit_matched_cap_intents import read
from exchange_blind_sleeves import prefix
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_native_panel_archive import dictionary, serialize
from test_preserve_intact_sleeve import side_bytes
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative

from sewable.core.sleeve_record import unpack_sleeves


def mark(panels):
    return hashlib.sha256(serialize(panels)).digest()[:8]


def pack_subset(doc, anchor, names):
    panels = doc["pattern"]["panels"]
    delta = {k: panels[k] for k in names if panels[k] != anchor["pattern"]["panels"][k]}
    if not delta:
        return b""
    enc = zlib.compressobj(level=9, zdict=dictionary(anchor))
    return enc.compress(serialize(delta)) + enc.flush()


def apply_packet(wire, incoming, bounds, draft, future, tagged):
    q = unpack_sleeves(wire[:2], bounds)
    anchor = draft(q)
    cut = deepcopy(incoming)
    begin = 10 if tagged else 2
    if not tagged or wire[2:10] != mark(incoming["pattern"]["panels"]):
        panels = anchor["pattern"]["panels"].copy()
        if len(wire) > begin:
            dec = zlib.decompressobj(zdict=dictionary(anchor))
            updates = json.loads(dec.decompress(wire[begin:]) + dec.flush())
            if not dec.eof or dec.unused_data or not updates.keys() <= panels.keys():
                raise ValueError("Invalid panel supplement")
            panels.update(updates)
        if panels.keys() != cut["pattern"]["panels"].keys():
            raise ValueError("Incompatible incoming panel roster")
        cut["pattern"]["panels"] = panels
    return cut, relative(cut, anchor, draft(future(q)))


def select(doc, goal, head, anchor, act):
    all_names = set(doc["pattern"]["panels"])
    subsets = {
        "template": set(),
        "backs": {n for n in SLEEVES if n.endswith("_b")},
        "sleeves": SLEEVES,
        "others": all_names - SLEEVES,
        "all": all_names,
    }
    options = sorted(
        (
            (head + pack_subset(doc, anchor, names), group)
            for group, names in subsets.items()
        ),
        key=lambda x: len(x[0]),
    )
    for wire, group in options:
        repaired, edited = apply_packet(
            wire, doc, act.bounds, act.draft, act.future, False
        )
        if metric(repaired, doc)["full"] and metric(edited, goal)["full"]:
            return wire, group, 1
    return head + pack_subset(doc, anchor, all_names), "all", 0


def assess(data, item, rank):
    act = prepare_actions(data, item)
    sample = data.joinpath(*item["gid"].split("__"))
    cfg = load_yaml(sample / (sample.name + "_design_params.yaml"))["design"]
    docs = {"release": act.source, "redraft": act.draft(act.declared)}
    goals = {"release": act.target, "redraft": act.draft(act.future(act.declared))}
    rows = []
    for src, doc in docs.items():
        head = prefix(doc, cfg)[:2]
        anchor = act.draft(unpack_sleeves(head, act.bounds))
        plain, group, passed = select(doc, goals[src], head, anchor, act)
        tagged = head + mark(doc["pattern"]["panels"]) + plain[2:]
        for receipt, inc in docs.items():
            intact = [
                s for s in ("left", "right") if side_bytes(inc, s) == side_bytes(doc, s)
            ]
            for k, wire in (("checked", plain), ("checked_tag", tagged)):
                cut, edit = apply_packet(
                    wire, inc, act.bounds, act.draft, act.future, k == "checked_tag"
                )
                rp, ep = metric(cut, doc), metric(edit, goals[src])
                rows.append(
                    {
                        "rank": rank,
                        "source": src,
                        "receipt": receipt,
                        "method": k,
                        "group": group,
                        "sender_pass": passed,
                        "bytes": len(wire),
                        "repair": rp["full"],
                        "edit": ep["full"],
                        "joint": int(rp["full"] and ep["full"]),
                        "repair_mm": rp["sleeve_mm"],
                        "edit_mm": ep["sleeve_mm"],
                        "intact_sides": len(intact),
                        "intact_preserved": sum(
                            side_bytes(cut, s) == side_bytes(doc, s) for s in intact
                        ),
                    }
                )
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    if read(a.previous / "protocol.json")["cohort"] != digest(plan):
        raise ValueError("Wrong native archive cohort")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "archive": digest(a.previous / "scores.csv"),
            "code": digest(Path(__file__)),
            "sender": "compare actual compressed lengths of five fixed panel groups; choose shortest passing source repair and specified future edit; no incoming cut; optional eight-byte whole-panel equality marker",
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
