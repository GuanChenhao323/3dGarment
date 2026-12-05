"""Screen a unilateral author record on the intact design before observing either damaged receipt."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from exchange_sleeve_refinements import author_record
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from score_mixed_sleeve_query_budget import ARMS, index
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_record import unpack_sleeves


def escape(side, q, bounds):
    hi = bounds[side][1]
    tick = max(1, round(1023 * (q - 1) / (hi - 1)))
    return bytes([248 + 4 * side + (tick >> 8), tick & 255])


def unpack_escape(packet, bounds):
    header, low = packet
    if header < 248:
        raise ValueError("Not an extended unilateral record")
    side, high = divmod(header - 248, 4)
    tick = 256 * high + low
    if not tick:
        raise ValueError("Active side requires a positive tick")
    pair = [1.0, 1.0]
    pair[side] += tick * (bounds[side][1] - 1) / 1023
    return tuple(pair)


def run(a):
    plan = a.cohort / "protocol.json"
    roster = read(plan)["roster"]
    if a.precision:
        if read(a.precision / "protocol.json")["cohort"] != digest(plan):
            raise ValueError("Different precision cohort")
        path = a.precision / "scores.csv"
        ref = index(table(path), "declared_parameters_7")
        inputs = [digest(path)]
        prefix = ""
    elif a.batches:
        ref = index([r for f in a.batches for r in table(f)])
        inputs = [digest(f) for f in a.batches]
        prefix = "full_"
    else:
        ref, inputs, prefix = None, [], ""
    if ref is not None and ref.keys() != {
        (n, arm) for n in range(1, len(roster) + 1) for arm in ARMS
    }:
        raise ValueError("Incomplete frozen receipt scores")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "code": digest(Path(__file__)),
            "input_scores": inputs,
            "trigger": "intact source repair or edit fails registered tolerance",
            "width": 10,
        },
    )
    all_rows = []
    for n, item in enumerate(roster, 1):
        if item["mask"] not in ("10", "01"):
            continue
        dest = a.out / f"r{n:03}.csv"
        if not dest.exists():
            bounds, base, full = author_record(a.data, item)
            folder = a.data.joinpath(*item["gid"].split("__"))
            design = load_yaml(folder / (folder.name + "_design_params.yaml"))["design"]
            truth = tuple(
                s["sleeve"]["connect_ruffle"]["v"] for s in (design["left"], design)
            )
            author = prepare_actions(a.data, item, truth)
            q6 = unpack_sleeves(full, bounds)
            r, e = author.grade(q6)
            use_extra = not (r["full"] and e["full"])
            side = item["mask"].index("1")
            extended = escape(side, truth[side], bounds) if use_extra else base
            qs = unpack_escape(extended, bounds) if use_extra else q6
            author_fix, author_edit = author.grade(qs)
            rows = []
            for arm, received in zip(ARMS, ((1.0, 1.0), (1.5, 1.5)), strict=True):
                received_actions = None
                if ref is None:
                    received_actions = prepare_actions(a.data, item, received)
                    fr, fe = received_actions.grade(q6)
                    baseline = {
                        "source_mask": item["mask"],
                        "repair": fr["full"],
                        "edit": fe["full"],
                        "repair_mm": fr["sleeve_mm"],
                        "edit_mm": fe["sleeve_mm"],
                        "cap_mm": fe["cap_mm"],
                    }
                else:
                    baseline = ref[n, arm]
                if baseline["source_mask"] != item["mask"]:
                    raise ValueError("Different garment")
                if use_extra:
                    if received_actions is None:
                        received_actions = prepare_actions(a.data, item, received)
                    f, g = received_actions.grade(qs)
                    fix, edit, rm, em, cap = (
                        f["full"],
                        g["full"],
                        f["sleeve_mm"],
                        g["sleeve_mm"],
                        g["cap_mm"],
                    )
                else:
                    fix, edit = (
                        int(baseline[prefix + "repair"]),
                        int(baseline[prefix + "edit"]),
                    )
                    rm, em = (
                        float(baseline[prefix + "repair_mm"]),
                        float(baseline[prefix + "edit_mm"]),
                    )
                    cap = float(baseline["full_edit_cap_mm" if prefix else "cap_mm"])
                rows.append(
                    {
                        "rank": n,
                        "arm": arm,
                        "source_mask": item["mask"],
                        "author_six_pass": int(not use_extra),
                        "author_six_edit_mm": e["sleeve_mm"],
                        "author_six_cap_mm": e["cap_mm"],
                        "sent_bytes": len(extended),
                        "author_sent_pass": author_fix["full"] * author_edit["full"],
                        "original_joint": int(baseline[prefix + "repair"])
                        * int(baseline[prefix + "edit"]),
                        "repair": fix,
                        "edit": edit,
                        "joint": fix * edit,
                        "repair_mm": rm,
                        "edit_mm": em,
                        "cap_mm": cap,
                    }
                )
            atomic_table(dest, rows)
        all_rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "out"):
        p.add_argument(name, type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--precision", type=Path)
    g.add_argument("--batches", nargs="+", type=Path)
    g.add_argument(
        "--direct",
        action="store_true",
        help="Execute both receipt baselines after the author chooses its packet.",
    )
    run(p.parse_args())
