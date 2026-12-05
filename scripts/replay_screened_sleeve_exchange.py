"""Replay one framed mixed batch, including unilateral escape bytes, before native CAD grading."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from exchange_sleeve_refinements import author_record, receive, request, requested
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from refine_one_byte_sleeves import refinement
from register_paired_sleeve_bodies import load_yaml
from score_mixed_sleeve_query_budget import ARMS, index
from screen_unilateral_record_precision import escape, unpack_escape
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_record import unpack_sleeves


def initial_message(data, roster):
    headers, suffix = bytearray(), bytearray()
    replies, ranges = {}, []
    for i, item in enumerate(roster):
        bounds, base, full = author_record(data, item)
        ranges.append(bounds)
        if 0 < base[0] < 127:
            folder = data.joinpath(*item["gid"].split("__"))
            d = load_yaml(folder / (folder.name + "_design_params.yaml"))["design"]
            truth = tuple(s["sleeve"]["connect_ruffle"]["v"] for s in (d["left"], d))
            fix, edit = prepare_actions(data, item, truth).grade(
                unpack_sleeves(full, bounds)
            )
            if not (fix["full"] and edit["full"]):
                side = item["mask"].index("1")
                base = escape(side, truth[side], bounds)
                suffix.extend(base[1:])
        elif base[0] >= 127:
            replies[i] = refinement(full)
        headers.append(base[0])
    return bytes(headers + suffix), replies, ranges


def split_message(message, count):
    headers = message[:count]
    if len(headers) != count:
        raise ValueError("Truncated headers")
    escaped = [i for i, b in enumerate(headers) if b >= 248]
    suffix = dict(zip(escaped, message[count:], strict=True))
    ordinary = [i for i in range(count) if i not in suffix]
    return headers, suffix, ordinary


def run(a):
    plan = a.cohort / "protocol.json"
    roster = read(plan)["roster"]
    if read(a.geometry / "protocol.json")["cohort"] != digest(plan):
        raise ValueError("Different graph cohort")
    path = a.geometry / "scores.csv"
    graph = index(table(path), "component_graph_mesh")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "observations": digest(path),
            "code": digest(Path(__file__)),
            "sender_screen": digest(
                Path(__file__).with_name("screen_unilateral_record_precision.py")
            ),
            "framing": "known batch count; headers then unilateral low bytes in enrollment order",
        },
    )
    message, answers, bounds = initial_message(a.data, roster)
    count = len(roster)
    headers, suffix, ordinary = split_message(message, count)
    compact = bytes(headers[i] for i in ordinary)
    rows = []
    for arm, damaged in zip(ARMS, ((1.0, 1.0), (1.5, 1.5)), strict=True):
        g = [graph[i + 1, arm] for i in ordinary]
        bitmap = request(compact, g)
        selection = [ordinary[j] for j in requested(compact, bitmap)]
        reply = b"".join(answers[i] for i in selection)
        decoded = dict(
            zip(
                ordinary,
                receive(compact, bitmap, reply, [bounds[i] for i in ordinary], g),
                strict=True,
            )
        )
        for i, low in suffix.items():
            decoded[i] = unpack_escape(bytes([headers[i], low]), bounds[i])
        for i, item in enumerate(roster):
            dest = a.out / f"r{i + 1:03}_{arm}.csv"
            if not dest.exists():
                fix, edit = prepare_actions(a.data, item, damaged).grade(decoded[i])
                atomic_table(
                    dest,
                    [
                        {
                            "rank": i + 1,
                            "arm": arm,
                            "source_mask": item["mask"],
                            "escaped": int(i in suffix),
                            "requested": int(i in selection),
                            "initial_bytes": len(message),
                            "reverse_bytes": len(bitmap),
                            "reply_bytes": len(reply),
                            "left_q": decoded[i][0],
                            "right_q": decoded[i][1],
                            "repair": fix["full"],
                            "edit": edit["full"],
                            "repair_mm": fix["sleeve_mm"],
                            "edit_mm": edit["sleeve_mm"],
                            "cap_mm": edit["cap_mm"],
                        }
                    ],
                )
            rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "geometry", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
