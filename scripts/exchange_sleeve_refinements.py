"""Exchange a bitmap of bilateral flag contradictions and verify both native endpoints."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from refine_one_byte_sleeves import refinement, resolve
from register_paired_sleeve_bodies import load_yaml
from score_mixed_sleeve_query_budget import ARMS, index
from summarize_mixed_export_edits import read as table
from test_one_byte_sleeve_handoff import decode, encode
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_record import pack_sleeves


def author_record(data, item):
    folder = data.joinpath(*item["gid"].split("__"))
    cfg = folder / (folder.name + "_design_params.yaml")
    if digest(cfg) != item["design"]:
        raise ValueError("Changed design")
    design = load_yaml(cfg)["design"]
    leaves = [s["sleeve"]["connect_ruffle"] for s in (design["left"], design)]
    qs = [v["v"] for v in leaves]
    ranges = [v["range"] for v in leaves]
    mask = "".join(str(int(q > 1)) for q in qs)
    if mask != item["mask"]:
        raise ValueError("Different sender state")
    return (
        ranges,
        encode(mask, qs, ranges, "modulo"),
        pack_sleeves(mask, qs, ranges, bilateral_bits=7),
    )


def request(base, graph):
    flags = [
        not int(g["returned"]) or g["selected"] != "11"
        for b, g in zip(base, graph, strict=True)
        if b >= 127
    ]
    payload = bytearray((len(flags) + 7) // 8)
    for i, flag in enumerate(flags):
        payload[i // 8] |= int(flag) << (7 - i % 8)
    return bytes(payload)


def requested(base, bitmap):
    bilateral = [i for i, b in enumerate(base) if b >= 127]
    if len(bitmap) != (len(bilateral) + 7) // 8:
        raise ValueError("Wrong request bitmap length")
    if len(bilateral) % 8 and bitmap[-1] & ((1 << (-len(bilateral) % 8)) - 1):
        raise ValueError("Nonzero request padding")
    return [n for i, n in enumerate(bilateral) if bitmap[i // 8] & (1 << (7 - i % 8))]


def receive(base, bitmap, response, bounds, graph):
    extra = dict(zip(requested(base, bitmap), response, strict=True))
    result = []
    for i, (b, ranges, g) in enumerate(zip(base, bounds, graph, strict=True)):
        packet = bytes([b])
        if i in extra:
            pair = resolve(packet, bytes([extra[i]]), ranges)
        else:
            hint = (
                tuple(float(g[k]) for k in ("left_q", "right_q"))
                if int(g["returned"])
                else None
            )
            pair = decode(packet, ranges, "modulo", hint)
        result.append(pair)
    return result


def run(a):
    plan = a.cohort / "protocol.json"
    study = read(a.base / "protocol.json")
    if (
        study["cohort"] != digest(plan)
        or study["geometry"] != digest(a.geometry / "scores.csv")
        or study["precision"] != digest(a.precision / "scores.csv")
    ):
        raise ValueError("Different endpoint study")
    graph = index(table(a.geometry / "scores.csv"), "component_graph_mesh")
    initial = index(table(a.base / "scores.csv"), "modulo_graph")
    final = index(table(a.precision / "scores.csv"), "declared_parameters_7")
    bounds, base, extra = [], bytearray(), {}
    for i, item in enumerate(read(plan)["roster"]):
        ranges, packet, full = author_record(a.data, item)
        base.extend(packet)
        if packet[0] >= 127:
            extra[i] = refinement(full)
        bounds.append(ranges)
    rows, passes = [], []
    for arm in ARMS:
        ordered_graph = [graph[i + 1, arm] for i in range(len(base))]
        bitmap = request(base, ordered_graph)
        selected = requested(base, bitmap)
        response = b"".join(extra[i] for i in selected)
        decoded = receive(base, bitmap, response, bounds, ordered_graph)
        accepted = set()
        for i, qs in enumerate(decoded):
            expected = (final if i in selected else initial)[i + 1, arm]
            if any(
                abs(q - float(expected[k])) > 1e-12
                for q, k in zip(qs, ("left_q", "right_q"), strict=True)
            ):
                raise ValueError("Receiver differs from native CAD endpoint")
            if int(expected["joint"]):
                accepted.add(i + 1)
        passes.append(accepted)
        rows.append(
            {
                "method": "flag_contradiction",
                "arm": arm,
                "n": len(base),
                "bilateral": len(extra),
                "base_bytes": len(base),
                "request_bitmap": bitmap.hex(),
                "request_bytes": len(bitmap),
                "requested": " ".join(str(i + 1) for i in selected),
                "reply_bytes": len(response),
                "forward_bytes": len(base) + len(response),
                "total_bytes": len(base) + len(response) + len(bitmap),
                "complete_records_bytes": len(base) + len(extra),
                "joint": len(accepted),
            }
        )
    atomic_table(
        a.out, [dict(row, both_receipts=len(set.intersection(*passes))) for row in rows]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "geometry", "precision", "base", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
