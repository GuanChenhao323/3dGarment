"""Decode one author byte using only the receiver's frozen drape measurements."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_sleeve_material_repair import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_record import pack_sleeves, unpack_sleeves


def label(tick, partition):
    if partition == "interval":
        return (tick - 1) * 11 // 127
    if partition == "modulo":
        return (tick - 1) % 11
    raise ValueError("Unknown partition")


def encode(mask, ratios, bounds, partition):
    packet = pack_sleeves(mask, ratios, bounds, bilateral_bits=7)
    if mask == "00":
        value = 0
    elif mask in ("10", "01"):
        tick = packet[0] & 63
        value = tick if mask == "10" else 63 + tick
    else:
        word = int.from_bytes(packet, "big")
        left, right = (word >> 7) & 127, word & 127
        value = 127 + 11 * label(left, partition) + label(right, partition)
    return bytes([value])


def decode(packet, bounds, partition, hint):
    (value,) = packet
    if value < 127:
        if value == 0:
            legacy = 0
        elif value <= 63:
            legacy = 128 + value
        else:
            legacy = 64 + value - 63
        return unpack_sleeves(bytes([legacy]), bounds)
    if value >= 248:
        raise ValueError("Reserved byte")
    fields = divmod(value - 127, 11)
    pair = []
    for i, (field, (_, hi)) in enumerate(zip(fields, bounds, strict=True)):
        ticks = [t for t in range(1, 128) if label(t, partition) == field]
        estimate = (
            (ticks[0] + ticks[-1]) / 2
            if hint is None
            else 127 * (hint[i] - 1) / (hi - 1)
        )
        best = min(ticks, key=lambda t: abs(t - estimate))
        pair.append(1 + best * (hi - 1) / 127)
    return tuple(pair)


def run(a):
    plan = a.cohort / "protocol.json"
    for folder in (a.geometry, a.precision):
        if read(folder / "protocol.json")["cohort"] != digest(plan):
            raise ValueError("Unmatched cohort")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "geometry": digest(a.geometry / "scores.csv"),
            "precision": digest(a.precision / "scores.csv"),
            "code": digest(Path(__file__)),
            "partitions": ["interval", "modulo"],
            "side_information": "component_graph_mesh",
            "tie": "smaller tick",
            "absent_hint": "midpoint of label support",
        },
    )

    def index(folder, method):
        return {
            (int(r["rank"]), r["arm"]): r
            for r in table(folder / "scores.csv")
            if r["method"] == method
        }

    graphs = index(a.geometry, "component_graph_mesh")
    refs = index(a.precision, "declared_parameters_7")
    all_rows = []
    for n, item in enumerate(read(plan)["roster"], 1):
        dest = a.out / f"r{n:03}.csv"
        if not dest.exists():
            folder = a.data.joinpath(*item["gid"].split("__"))
            cfg = folder / (folder.name + "_design_params.yaml")
            if digest(cfg) != item["design"]:
                raise ValueError("Changed original design")
            design = load_yaml(cfg)["design"]
            settings = [s["sleeve"]["connect_ruffle"] for s in (design["left"], design)]
            bounds = [s["range"] for s in settings]
            ratios = [s["v"] for s in settings]
            mask = "".join(str(int(q > 1)) for q in ratios)
            if mask != item["mask"]:
                raise ValueError("Original side flags changed")
            packets = {
                p: encode(mask, ratios, bounds, p) for p in ("interval", "modulo")
            }
            rows = []
            for arm, received in (("plain", (1.0, 1.0)), ("both_1.50", (1.5, 1.5))):
                ref, graph = refs[n, arm], graphs[n, arm]
                oracle = tuple(float(ref[k]) for k in ("left_q", "right_q"))
                hint = (
                    tuple(float(graph[k]) for k in ("left_q", "right_q"))
                    if int(graph["returned"])
                    else None
                )
                actions = None
                for partition, use_hint in (
                    ("interval", False),
                    ("interval", True),
                    ("modulo", True),
                ):
                    qs = decode(
                        packets[partition],
                        bounds,
                        partition,
                        hint if use_hint else None,
                    )
                    equal = all(
                        abs(x - y) < 1e-12 for x, y in zip(qs, oracle, strict=True)
                    )
                    if mask != "11" and not equal:
                        raise ValueError("One-byte unilateral reconstruction changed")
                    if equal:
                        fix, edit = int(ref["repair"]), int(ref["edit"])
                        fix_mm, edit_mm = float(ref["repair_mm"]), float(ref["edit_mm"])
                    else:
                        if actions is None:
                            actions = prepare_actions(a.data, item, received)
                        f, e = actions.grade(qs)
                        fix, edit, fix_mm, edit_mm = (
                            f["full"],
                            e["full"],
                            f["sleeve_mm"],
                            e["sleeve_mm"],
                        )
                    rows.append(
                        {
                            "rank": n,
                            "arm": arm,
                            "method": partition + ("_graph" if use_hint else "_center"),
                            "source_mask": mask,
                            "hint_available": int(hint is not None),
                            "bytes": len(packets[partition]),
                            "selected": "".join(str(int(q > 1)) for q in qs),
                            "exact": int(mask == "".join(str(int(q > 1)) for q in qs)),
                            "same_as_full": int(equal),
                            "repair": fix,
                            "edit": edit,
                            "joint": fix * edit,
                            "repair_mm": fix_mm,
                            "edit_mm": edit_mm,
                            "left_q": qs[0],
                            "right_q": qs[1],
                        }
                    )
            atomic_table(dest, rows)
        all_rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "geometry", "precision", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
