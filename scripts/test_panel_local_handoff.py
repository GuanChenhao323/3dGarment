"""Compare whole-cut and per-panel integrity tags on mixed native-version receipts."""

import argparse
import hashlib
from copy import deepcopy
from pathlib import Path

from diagnose_native_cap_handoff import SLEEVES
from edit_matched_cap_intents import read
from exchange_blind_sleeves import prefix
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_checked_panel_archive import apply_packet, mark, select
from test_mixed_missing_gathers import prepare_actions
from test_native_panel_archive import serialize
from test_published_single_gather_edits import atomic_table, metric
from test_source_relative_sleeve_substitution import relative

from sewable.core.sleeve_record import unpack_sleeves


def tags(panels, mode):
    if mode == "whole64":
        return mark(panels)
    n = len(panels)
    bits = 64 if mode == "panel64" else 16 * n
    value = 0
    for i, name in enumerate(sorted(panels)):
        width = bits // n + int(i < bits % n)
        digest_value = int.from_bytes(
            hashlib.sha256(serialize(panels[name])).digest(), "big"
        )
        value = (value << width) | (digest_value >> (256 - width))
    return value.to_bytes(bits // 8, "big")


def receive(wire, inc, mode, act):
    panels = inc["pattern"]["panels"]
    size = 2 * len(panels) if mode == "panel16each" else 8
    tag, plain = wire[2 : 2 + size], wire[:2] + wire[2 + size :]
    if mode == "whole64":
        return apply_packet(wire, inc, act.bounds, act.draft, act.future, True)
    cut, _ = apply_packet(plain, inc, act.bounds, act.draft, act.future, False)
    different = int.from_bytes(tag, "big") ^ int.from_bytes(tags(panels, mode), "big")
    n = len(panels)
    for i, name in reversed(list(enumerate(sorted(panels)))):
        width = size * 8 // n + int(i < (size * 8) % n)
        if different & ((1 << width) - 1) == 0:
            cut["pattern"]["panels"][name] = panels[name]
        different >>= width
    q = unpack_sleeves(wire[:2], act.bounds)
    return cut, relative(cut, act.draft(q), act.draft(act.future(q)))


def assess(a, item, rank):
    act = prepare_actions(a.data, item)
    folder = a.data.joinpath(*item["gid"].split("__"))
    cfg = load_yaml(folder / (folder.name + "_design_params.yaml"))["design"]
    docs = {"release": act.source, "redraft": act.draft(act.declared)}
    goals = {"release": act.target, "redraft": act.draft(act.future(act.declared))}
    rows = []
    for src, other in (("release", "redraft"), ("redraft", "release")):
        doc = docs[src]
        panels = doc["pattern"]["panels"]
        head = prefix(doc, cfg)[:2]
        anchor = act.draft(unpack_sleeves(head, act.bounds))
        plain, group, _ = select(doc, goals[src], head, anchor, act)
        for arm, swap in (
            ("intact", set()),
            ("left_sleeve", {"left_sleeve_f", "left_sleeve_b"}),
            ("other_panels", panels.keys() - SLEEVES),
            ("all", set(panels)),
        ):
            inc = deepcopy(doc)
            for name in swap:
                inc["pattern"]["panels"][name] = docs[other]["pattern"]["panels"][name]
            intact = [k for k in panels if panels[k] == inc["pattern"]["panels"][k]]
            altered = panels.keys() - set(intact)
            for mode in ("whole64", "panel64", "panel16each"):
                packet = head + tags(panels, mode) + plain[2:]
                cut, edit = receive(packet, inc, mode, act)
                out = cut["pattern"]["panels"]
                rp, ep = metric(cut, doc), metric(edit, goals[src])
                rows.append(
                    {
                        "rank": rank,
                        "source": src,
                        "arm": arm,
                        "method": mode,
                        "group": group,
                        "bytes": len(packet),
                        "joint": int(rp["full"] and ep["full"]),
                        "repair_mm": rp["sleeve_mm"],
                        "edit_mm": ep["sleeve_mm"],
                        "intact": len(intact),
                        "preserved": sum(out[k] == panels[k] for k in intact),
                        "changed": len(altered),
                        "changed_kept": sum(
                            out[k] == inc["pattern"]["panels"][k] for k in altered
                        ),
                    }
                )
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    if read(a.previous / "protocol.json")["cohort"] != digest(plan):
        raise ValueError("Different registered panel set")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "previous": digest(a.previous / "scores.csv"),
            "code": digest(Path(__file__)),
            "arms": ["intact", "left sleeve", "non-sleeve panels", "all panels"],
            "tags": "whole 64 bits; 64 bits distributed evenly in sorted panel order; 16 bits each; same supplement and editor",
            "intact": "exact native panel content, independent of which panels were selected for substitution",
        },
    )
    rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        if item["mask"] == "11":
            out = a.out / f"r{rank:03}.csv"
            if not out.exists():
                atomic_table(out, assess(a, item, rank))
            rows.extend(table(out))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "previous", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
