"""Compare full and interactive records with identical bit packing, garment order and CAD targets."""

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
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_batch import pack_batch, unpack_batch
from sewable.core.sleeve_record import unpack_sleeves


def transport(full, bounds, graph):
    direct = pack_batch(full, residues=False)
    if unpack_batch(direct, len(full), residues=False) != full:
        raise ValueError("Direct one-way framing altered a source record")
    initial = pack_batch(full, residues=True)
    base = unpack_batch(initial, len(full), residues=True)
    normal = [i for i, p in enumerate(base) if len(p) == 1]
    headers = bytes(base[i][0] for i in normal)
    g = [graph[i] for i in normal]
    bitmap = request(headers, g)
    asked = [normal[i] for i in requested(headers, bitmap)]
    reply = b"".join(refinement(full[i]) for i in asked)
    decoded = receive(headers, bitmap, reply, [bounds[i] for i in normal], g)
    pairs = dict(zip(normal, decoded, strict=True))
    for i, p in enumerate(base):
        if len(p) == 2:
            pairs[i] = unpack_escape(p, bounds[i])
    for i, p in enumerate(full):
        expected = (
            unpack_escape(p, bounds[i]) if p[0] >= 248 else unpack_sleeves(p, bounds[i])
        )
        if pairs[i] != expected:
            raise ValueError(
                "Interactive endpoint differs from the graded full endpoint"
            )
    return len(direct), len(initial), len(bitmap), len(reply)


def run(a):
    plan = a.cohort / "protocol.json"
    ds = (a.geometry, a.precision, a.screen)
    if any(read(d / "protocol.json")["cohort"] != digest(plan) for d in ds):
        raise ValueError("Different registered cohort")
    roster = read(plan)["roster"]
    graph = index(table(a.geometry / "scores.csv"), "component_graph_mesh")
    truth = index(table(a.precision / "scores.csv"), "declared_parameters_7")
    screen = index(table(a.screen / "scores.csv"))
    bounds, original, adaptive = [], [], []
    for n, item in enumerate(roster, 1):
        ranges, _, full = author_record(a.data, item)
        bounds.append(ranges)
        original.append(full)
        record = full
        if item["mask"] in ("01", "10"):
            states = [screen[n, k] for k in ARMS]
            if (
                len(
                    {
                        (r["author_six_pass"], r["sent_bytes"], r["source_mask"])
                        for r in states
                    }
                )
                != 1
                or states[0]["source_mask"] != item["mask"]
            ):
                raise ValueError(
                    "Sender decision depends on receipt or changed enrollment"
                )
            if states[0]["author_six_pass"] == "0":
                folder = a.data.joinpath(*item["gid"].split("__"))
                d = load_yaml(folder / (folder.name + "_design_params.yaml"))["design"]
                side = item["mask"].index("1")
                ratio = (d["left"], d)[side]["sleeve"]["connect_ruffle"]["v"]
                record = escape(side, ratio, ranges)
            if len(record) != int(states[0]["sent_bytes"]):
                raise ValueError("Unexpected sender record width")
        adaptive.append(record)
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "inputs": [digest(d / "scores.csv") for d in ds],
            "codec": digest(
                Path(__file__).resolve().parents[1] / "sewable/core/sleeve_batch.py"
            ),
            "audit": digest(Path(__file__)),
            "groups": "consecutive in enrollment order; one shared batch byte boundary per stream",
        },
    )
    rows = []
    for name, records in (("fixed", original), ("screened", adaptive)):
        for arm in ARMS:
            g = [graph[n, arm] for n in range(1, len(roster) + 1)]
            accepted = 0
            for n, (p, ranges) in enumerate(zip(records, bounds, strict=True), 1):
                r = truth[n, arm]
                if p[0] >= 248:
                    r = screen[n, arm]
                elif tuple(
                    float(r[k]) for k in ("left_q", "right_q")
                ) != unpack_sleeves(p, ranges):
                    raise ValueError("Source packet differs from native CAD score")
                accepted += int(r["joint"])
            for size in dict.fromkeys([1, 4, 8, 16, len(roster)]):
                groups = [
                    transport(
                        records[i : i + size], bounds[i : i + size], g[i : i + size]
                    )
                    for i in range(0, len(roster), size)
                ]
                direct, initial, bitmap, reply = map(sum, zip(*groups, strict=True))
                rows.append(
                    {
                        "method": name,
                        "arm": arm,
                        "designs": len(records),
                        "group_size": size,
                        "groups": len(groups),
                        "joint": accepted,
                        "direct": direct,
                        "initial": initial,
                        "reverse": bitmap,
                        "reply": reply,
                        "interactive": initial + bitmap + reply,
                        "byte_aligned_direct": sum(map(len, records)),
                        "byte_aligned_interactive": len(records)
                        + sum(p[0] >= 248 for p in records)
                        + bitmap
                        + reply,
                    }
                )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("data", "cohort", "geometry", "precision", "screen", "out"):
        p.add_argument(n, type=Path)
    run(p.parse_args())
