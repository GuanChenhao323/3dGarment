"""Request one extra author byte for selected bilateral garments after reading all base bytes."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from score_mixed_sleeve_query_budget import ARMS, index
from summarize_mixed_export_edits import read as read_table
from test_one_byte_sleeve_handoff import decode, encode
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_record import pack_sleeves, unpack_sleeves


def refinement(full):
    word = int.from_bytes(full, "big")
    left, right = (word >> 7) & 127, word & 127
    return bytes([12 * ((left - 1) // 11) + (right - 1) // 11])


def resolve(base, extra, bounds):
    low = divmod(base[0] - 127, 11)
    high = divmod(extra[0], 12)
    ticks = [1 + i + 11 * j for i, j in zip(low, high, strict=True)]
    if (
        len(base) != 1
        or len(extra) != 1
        or not 127 <= base[0] < 248
        or max(ticks) > 127
    ):
        raise ValueError("Invalid bilateral refinement")
    return tuple(
        1 + t * (hi - 1) / 127 for t, (_, hi) in zip(ticks, bounds, strict=True)
    )


def priority(base, bounds, graph):
    if not int(graph["returned"]):
        return (1, 1, 0.0)
    gaps = []
    for field, (_, hi), key in zip(
        divmod(base[0] - 127, 11), bounds, ("left_q", "right_q"), strict=True
    ):
        estimate = 127 * (float(graph[key]) - 1) / (hi - 1)
        distances = sorted(abs(t - estimate) for t in range(1 + field, 128, 11))
        gaps.append(distances[1] - distances[0])
    return (0, int(graph["selected"] != "11"), -min(gaps))


def run(a):
    plan = a.cohort / "protocol.json"
    if any(
        read(d / "protocol.json")["cohort"] != digest(plan)
        for d in (a.geometry, a.precision, a.base)
    ):
        raise ValueError("Unmatched sender and receiver studies")
    frozen = read(a.base / "protocol.json")
    if frozen["geometry"] != digest(a.geometry / "scores.csv") or frozen[
        "precision"
    ] != digest(a.precision / "scores.csv"):
        raise ValueError("Different endpoint scores")
    graph = index(read_table(a.geometry / "scores.csv"), "component_graph_mesh")
    initial = index(read_table(a.base / "scores.csv"), "modulo_graph")
    final = index(read_table(a.precision / "scores.csv"), "declared_parameters_7")
    roster = read(plan)["roster"]
    keys = {(n, arm) for n in range(1, len(roster) + 1) for arm in ARMS}
    if any(d.keys() != keys for d in (graph, initial, final)):
        raise ValueError("Incomplete paired enrollment")
    ranks = {}
    for n, item in enumerate(roster, 1):
        folder = a.data.joinpath(*item["gid"].split("__"))
        cfg = folder / (folder.name + "_design_params.yaml")
        if digest(cfg) != item["design"]:
            raise ValueError("Changed author program")
        design = load_yaml(cfg)["design"]
        leaves = [s["sleeve"]["connect_ruffle"] for s in (design["left"], design)]
        bounds = [s["range"] for s in leaves]
        ratios = [s["v"] for s in leaves]
        mask = "".join(str(int(q > 1)) for q in ratios)
        base = encode(mask, ratios, bounds, "modulo")
        full = pack_sleeves(mask, ratios, bounds, bilateral_bits=7)
        restored = (
            resolve(base, refinement(full), bounds)
            if base[0] >= 127
            else decode(base, bounds, "modulo", None)
        )
        if restored != unpack_sleeves(full, bounds):
            raise ValueError("Refinement does not reproduce full packet")
        for arm in ARMS:
            key = n, arm
            if any(
                abs(float(final[key][col]) - q) > 1e-12
                for col, q in zip(("left_q", "right_q"), restored, strict=True)
            ):
                raise ValueError("Full endpoint changed")
            if base[0] >= 127:
                ranks[key] = priority(base, bounds, graph[key])
            elif initial[key]["joint"] != final[key]["joint"]:
                raise ValueError("Unilateral endpoint changed")
    out = []
    bilateral = sum(arm == ARMS[0] for _, arm in ranks)
    for k in sorted({0, bilateral // 4, bilateral // 2, 3 * bilateral // 4, bilateral}):
        for rule in ("enrollment", "margin", "flags_then_margin"):
            rows, successes = [], []
            for arm in ARMS:
                ids = sorted(n for n, side in ranks if side == arm)
                if rule != "enrollment":
                    priorities = {}
                    for n in ids:
                        missing, contradiction, gap = ranks[n, arm]
                        priorities[n] = (
                            missing,
                            contradiction if rule == "flags_then_margin" else 0,
                            gap,
                        )
                    ids.sort(key=priorities.__getitem__, reverse=True)
                asked = set(ids[:k])
                accepted = {
                    n
                    for n in range(1, len(roster) + 1)
                    if int((final if n in asked else initial)[n, arm]["joint"])
                }
                successes.append(accepted)
                initial_count = sum(
                    int(r["joint"]) for (n, side), r in initial.items() if side == arm
                )
                gain = sum(
                    int(final[n, arm]["joint"]) - int(initial[n, arm]["joint"])
                    for n in ids
                )
                rows.append(
                    {
                        "method": rule,
                        "arm": arm,
                        "n": len(roster),
                        "bilateral": bilateral,
                        "base_bytes": len(roster),
                        "extra_bytes": k,
                        "total_bytes": len(roster) + k,
                        "queries": " ".join(map(str, sorted(asked))),
                        "joint": len(accepted),
                        "uniform_expected": initial_count
                        + (k * gain / bilateral if bilateral else 0),
                    }
                )
            out.extend(
                dict(row, both_receipts=len(set.intersection(*successes)))
                for row in rows
            )
    atomic_table(a.out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "geometry", "precision", "base", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
