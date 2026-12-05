"""Send bilateral refinements in one forward message when the source retains the original drape."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from exchange_sleeve_refinements import author_record, receive, request, requested
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from refine_one_byte_sleeves import refinement
from score_mixed_sleeve_query_budget import ARMS, index
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_batch import pack_batch, unpack_batch, unpack_batch_prefix
from sewable.core.sleeve_record import unpack_sleeves


def headers(packets):
    if any(len(p) != 1 for p in packets):
        raise ValueError("Expected the fixed one-byte first round")
    return bytes(p[0] for p in packets)


def encode(full, canonical, shared):
    first = pack_batch(full, residues=True)
    base = headers(unpack_batch(first, len(full), residues=True))
    flags = request(base, canonical)
    extra = b"".join(refinement(full[i]) for i in requested(base, flags))
    return first + (b"" if shared else flags) + extra


def decode(wire, bounds, hints, shared):
    first, offset = unpack_batch_prefix(wire, len(bounds), residues=True)
    base = headers(first)
    if shared:
        flags = request(base, hints)
    else:
        width = (sum(b >= 127 for b in base) + 7) // 8
        flags = wire[offset : offset + width]
        offset += width
    return receive(base, flags, wire[offset:], bounds, hints), set(
        requested(base, flags)
    )


def run(a):
    plan = a.cohort / "protocol.json"
    if any(
        read(p / "protocol.json")["cohort"] != digest(plan)
        for p in (a.geometry, a.precision)
    ):
        raise ValueError("Native targets or drape estimates belong to another cohort")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "geometry": digest(a.geometry / "scores.csv"),
            "precision": digest(a.precision / "scores.csv"),
            "source_view": "canonical plain receipt of original drape",
            "code": digest(Path(__file__)),
            "codec": digest(
                Path(__file__).resolve().parents[1] / "sewable/core/sleeve_batch.py"
            ),
        },
    )
    roster = read(plan)["roster"]
    graph = index(table(a.geometry / "scores.csv"), "component_graph_mesh")
    oracle = index(table(a.precision / "scores.csv"), "declared_parameters_7")
    records = [author_record(a.data, item) for item in roster]
    bounds = [r[0] for r in records]
    full = [r[2] for r in records]
    canonical = [graph[n, "plain"] for n in range(1, len(roster) + 1)]
    rows = []
    for size in dict.fromkeys((1, 4, 8, 16, len(roster))):
        for shared in (False, True):
            for arm, damaged in zip(ARMS, ((1.0, 1.0), (1.5, 1.5)), strict=True):
                sent = refinements = exact = passed = 0
                for start in range(0, len(roster), size):
                    group = slice(start, start + size)
                    payload = encode(full[group], canonical[group], shared)
                    receiver = (
                        canonical[group]
                        if shared
                        else [
                            graph[j, arm]
                            for j in range(start + 1, start + 1 + len(full[group]))
                        ]
                    )
                    pairs, selected = decode(payload, bounds[group], receiver, shared)
                    sent += len(payload)
                    refinements += len(selected)
                    for j, pair in enumerate(pairs, start=start):
                        target = unpack_sleeves(full[j], bounds[j])
                        old = oracle[j + 1, arm]
                        if (
                            tuple(float(old[k]) for k in ("left_q", "right_q"))
                            != target
                        ):
                            raise ValueError("Native score does not match the source")
                        if pair == target:
                            exact += 1
                            passed += int(old["joint"])
                        else:
                            repair, edit = prepare_actions(
                                a.data, roster[j], damaged
                            ).grade(pair)
                            passed += int(repair["full"] and edit["full"])
                rows.append(
                    {
                        "method": "shared_canonical" if shared else "sender_bitmap",
                        "arm": arm,
                        "designs": len(roster),
                        "group_size": size,
                        "forward_bytes": sent,
                        "reverse_bytes": 0,
                        "messages_per_group": 1,
                        "refinements": refinements,
                        "same_as_full": exact,
                        "joint": passed,
                    }
                )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "cohort", "geometry", "precision", "out"):
        parser.add_argument(key, type=Path)
    run(parser.parse_args())
