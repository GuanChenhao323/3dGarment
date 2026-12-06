"""Compare receipt-only rulers and bound success on identical variable-fullness receipts."""

import argparse
from collections import defaultdict
from copy import deepcopy
from functools import cache
from itertools import combinations
from pathlib import Path

import scipy
from bound_ambiguous_native_histories import placed_separation
from decode_native_six_bit_file import receipt_hash
from derive_native_length_plateau import SLEEVE_SOURCE, sleeves
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from infer_received_sleeve_length import ruler_length
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from screen_unselected_sleeve_collisions import ROSTER
from sleeve_source_seam_measurements import calibrated_class
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import SIDES, lengths, score
from test_published_single_gather_edits import atomic_table
from test_variable_sparse_sleeves import scenarios

from sewable.core.pattern import load_garmentcode


def compatible_bound(count, conflicts):
    for size in range(count, 0, -1):
        for subset in combinations(range(count), size):
            if not conflicts.intersection(combinations(subset, 2)):
                return size
    raise ValueError("Empty receipt group")


def evaluate(a, rank, item, enrolled):
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    design = folder / (folder.name + "_design_params.yaml")
    body = folder / (folder.name + "_body_measurements.yaml")
    if digest(design) != item["design"]:
        raise ValueError("Changed enrolled garment")
    public = load_yaml(design)["design"]
    del public["left"]["sleeve"]["length"]["v"]
    highs = []
    for branch in (public["left"], public):
        slot = branch["sleeve"]["connect_ruffle"]
        highs.append(slot["range"][1])
        del slot["v"]

    @cache
    def cut(q, length, edit=False):
        cfg = deepcopy(public)
        cfg["left"]["sleeve"]["length"]["v"] = length
        for v, hi, branch in zip(q, highs, (cfg["left"], cfg), strict=True):
            branch["sleeve"]["connect_ruffle"]["v"] = (
                min(hi, v + 0.05) if edit and v > 1 else v
            )
        return draft_design(gid, folder, cfg, body_file=body)

    @cache
    def inspect(q, length):
        doc = cut(q, length)
        pat = load_garmentcode(doc, derive_flip=False)
        pairs = lengths(doc)
        raw = tuple(pairs[:, 0] / pairs[:, 1])
        measured = tuple(
            min(hi, max(1.0, ratio)) if calibrated_class(pat, 0.1, side) else 1.0
            for side, ratio, hi in zip(SIDES, raw, highs, strict=True)
        )
        return receipt_hash(doc), ruler_length(doc, public, body), raw, measured

    rows, groups = [], defaultdict(list)
    cases = [
        r for r in enrolled if int(r["rank"]) == rank and r["method"] == "exact_amount"
    ]
    if (
        len({(r["half"], r["mask"], r["damage"]) for r in cases}) != 32
        or len(cases) != 32
    ):
        raise ValueError("Incomplete paired reference")
    for r in cases:
        src = float(r["left"]), float(r["right"])
        length = float(r["length"])
        incoming = dict(scenarios(src, highs))[r["damage"]]
        fingerprint, est, raw, measured = inspect(incoming, length)
        if est != (float(r["estimated"]) if r["estimated"] else None) or raw != (
            float(r["read_left"]),
            float(r["read_right"]),
        ):
            raise ValueError("Receipt measurements differ from paired study")
        groups[(r["half"], length, fingerprint)].append(src)
        for method, q in (("receipt_ruler", measured), ("exact_receipt", incoming)):
            g = (
                [
                    score(cut(q, est, edit), cut(src, length, edit))
                    for edit in (False, True)
                ]
                if est is not None
                else [(False, None, None)] * 2
            )
            if method == "exact_receipt" and r["damage"] == "clean":
                for stage, (_, flat, placed) in zip(("repair", "edit"), g, strict=True):
                    for field, actual in (("flat", flat), ("placed", placed)):
                        prior = r[f"{stage}_{field}_mm"]
                        if actual != (float(prior) if prior else None):
                            raise ValueError(
                                "Clean control differs from exact-source replay"
                            )
            rows.append(
                {
                    "rank": rank,
                    "half": r["half"],
                    "mask": r["mask"],
                    "damage": r["damage"],
                    "method": method,
                    "receipt_sha256": fingerprint,
                    "left": q[0],
                    "right": q[1],
                    "repair_flat_mm": g[0][1],
                    "repair_placed_mm": g[0][2],
                    "edit_flat_mm": g[1][1],
                    "edit_placed_mm": g[1][2],
                    "joint": int(
                        all(ok and mm is not None and mm <= 3 for ok, _, mm in g)
                    ),
                }
            )
    bounds = []
    for (half, length, fingerprint), sources in groups.items():
        conflicts = set()
        for i, j in combinations(range(len(sources)), 2):
            gaps = [
                placed_separation(
                    cut(sources[i], length, edit), cut(sources[j], length, edit)
                )
                for edit in (False, True)
            ]
            # Use only numerical witnesses from comparable boundary samples.
            if any(mm is not None and mm > 6 for mm in gaps):
                conflicts.add((i, j))
        bounds.append(
            {
                "rank": rank,
                "half": half,
                "receipt_sha256": fingerprint,
                "commands": len(sources),
                "incompatible_pairs": len(conflicts),
                "success_upper": compatible_bound(len(sources), conflicts),
            }
        )
    return rows, bounds


def run(a):
    plan = a.cohort / "protocol.json"
    src = a.variable / "scores.csv"
    if (
        digest(plan) != ROSTER
        or read(a.variable / "protocol.json")["cohort"] != ROSTER
        or scipy.__version__ != "1.14.1"
        or digest(Path(sleeves.__file__)) != SLEEVE_SOURCE
    ):
        raise ValueError("Unexpected study or drafting edition")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "scores": digest(src),
            "cohort": ROSTER,
            "threshold_mm": 3,
            "ruler_step_mm": 0.1,
        },
    )
    enrolled = table(src)
    rows, bounds = [], []
    for rank, item in enumerate(read(plan)["roster"], 1):
        files = [a.out / f"rank_{rank}_{name}.csv" for name in ("scores", "bounds")]
        if not all(f.exists() for f in files):
            for path, records in zip(
                files, evaluate(a, rank, item, enrolled), strict=True
            ):
                atomic_table(path, records)
        rows.extend(table(files[0]))
        bounds.extend(table(files[1]))
    atomic_table(a.out / "bounds.csv", bounds)
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "variable", "out"):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
