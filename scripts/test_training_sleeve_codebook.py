"""Fit a source-only product quantizer on a bounded official training subset and grade native edits."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from edit_matched_cap_intents import read
from exchange_sleeve_refinements import author_record
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from score_mixed_sleeve_query_budget import ARMS, index
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_one_byte_sleeve_handoff import decode
from test_published_single_gather_edits import atomic_table


def optimal_centers(ticks, levels):
    weights = Counter(ticks)
    values = sorted(weights)
    n = len(values)
    if levels > n or not values or min(values) < 1 or max(values) > 127:
        raise ValueError("Insufficient distinct positive training levels")
    # In one dimension the nearest-center cells are contiguous. Solve all possible splits.
    costs = {}
    for i in range(n):
        w = s = q = 0
        for j in range(i, n):
            x = values[j]
            w += weights[x]
            s += weights[x] * x
            q += weights[x] * x * x
            c = round(s / w)
            costs[i, j + 1] = q - 2 * c * s + c * c * w, c
    solutions = {0: (0, ())}
    for k in range(1, levels + 1):
        prev = solutions
        solutions = {}
        for j in range(k, n + 1):
            solutions[j] = min(
                (d + costs[i, j][0], centers + (costs[i, j][1],))
                for i, (d, centers) in prev.items()
                if i < j
            )
    cost, centers = solutions[n]
    if sum(min((x - c) ** 2 for c in centers) for x in ticks) != cost:
        raise ValueError("Training distortion does not replay")
    return list(centers)


def fit(a):
    split = read(a.split)
    seen = {s.split("/")[-1] for key in ("test", "validation") for s in split[key]}
    names = [
        s
        for s in split["training"]
        if s.split("/")[-2] == "default_body" and s.split("/")[-1] not in seen
    ]
    names = sorted(names, key=lambda s: hashlib.sha256(s.encode()).digest())[:512]
    if len({s.split("/")[-1] for s in names}) != 512:
        raise ValueError("Overlapping or incomplete training subset")
    stamp = hashlib.sha256()
    ticks = []
    active_designs = 0
    for name in names:
        folder = a.data / name
        doc = folder / (folder.name + "_specification.json")
        cfg = folder / (folder.name + "_design_params.yaml")
        for part in (name, digest(cfg), digest(doc)):
            stamp.update(part.encode() + b"\n")
        panels = read(doc)["pattern"]["panels"]
        design = load_yaml(cfg)["design"]
        sides = [("right", design)]
        if design["left"]["enable_asym"]["v"]:
            sides.append(("left", design["left"]))
        count = len(ticks)
        for side, setting in sides:
            if not all(side + "_sleeve_" + h in panels for h in ("f", "b")):
                continue
            prop = setting["sleeve"]["connect_ruffle"]
            if prop["v"] > 1:
                v = (prop["v"] - 1) / (prop["range"][1] - 1)
                if not 0 < v <= 1:
                    raise ValueError("Invalid training parameter")
                ticks.append(max(1, round(127 * v)))
        active_designs += len(ticks) > count
    centers = optimal_centers(ticks, 11)
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "codebook.json",
        {
            "training_rows": len(names),
            "active_designs": active_designs,
            "active_observations": len(ticks),
            "official_split": digest(a.split),
            "training_inputs": stamp.hexdigest(),
            "centers": centers,
            "code": digest(Path(__file__)),
        },
    )


def grade(a):
    model = read(a.model / "codebook.json")
    plan = a.cohort / "protocol.json"
    roster = read(plan)
    if (
        roster["official_split"] != model["official_split"]
        or model["code"] != digest(Path(__file__))
        or read(a.precision / "protocol.json")["cohort"] != digest(plan)
    ):
        raise ValueError("Different trained model, split or native protocol")
    centers = model["centers"]
    ref = index(table(a.precision / "scores.csv"), "declared_parameters_7")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "codebook": digest(a.model / "codebook.json"),
            "full": digest(a.precision / "scores.csv"),
        },
    )
    rows = []
    for n, item in enumerate(roster["roster"], 1):
        path = a.out / f"r{n:03}.csv"
        if not path.exists():
            bounds, base, full = author_record(a.data, item)
            if item["mask"] == "11":
                ticks = divmod(int.from_bytes(full, "big"), 128)
                indices = [
                    min(range(11), key=lambda i: abs(centers[i] - t)) for t in ticks
                ]
                packet = bytes([127 + 11 * indices[0] + indices[1]])
            else:
                packet = base
            if packet[0] >= 127:
                pair = tuple(
                    1 + centers[i] * (hi - 1) / 127
                    for i, (_, hi) in zip(
                        divmod(packet[0] - 127, 11), bounds, strict=True
                    )
                )
            else:
                pair = decode(packet, bounds, "modulo", None)
            grades = []
            for arm, damaged in zip(ARMS, ((1.0, 1.0), (1.5, 1.5)), strict=True):
                old = ref[n, arm]
                if all(
                    q == float(old[k])
                    for q, k in zip(pair, ("left_q", "right_q"), strict=True)
                ):
                    rp, ep, rm, em, cap = [
                        old[k]
                        for k in ("repair", "edit", "repair_mm", "edit_mm", "cap_mm")
                    ]
                else:
                    repair, edit = prepare_actions(a.data, item, damaged).grade(pair)
                    rp, ep, rm, em, cap = (
                        repair["full"],
                        edit["full"],
                        repair["sleeve_mm"],
                        edit["sleeve_mm"],
                        edit["cap_mm"],
                    )
                grades.append(
                    {
                        "rank": n,
                        "arm": arm,
                        "source_mask": item["mask"],
                        "method": "trained_product",
                        "bytes": len(packet),
                        "repair": rp,
                        "edit": ep,
                        "joint": int(rp) * int(ep),
                        "repair_mm": rm,
                        "edit_mm": em,
                        "cap_mm": cap,
                    }
                )
            atomic_table(path, grades)
        rows.extend(table(path))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="operation", required=True)
    for op, keys in (
        (fit, ("data", "split", "out")),
        (grade, ("data", "model", "cohort", "precision", "out")),
    ):
        sp = commands.add_parser(op.__name__)
        for key in keys:
            sp.add_argument(key, type=Path)
        sp.set_defaults(run=op)
    args = p.parse_args()
    args.run(args)
