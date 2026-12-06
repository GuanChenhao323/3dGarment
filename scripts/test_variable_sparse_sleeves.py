"""Recover independently varying sleeve fullness and unreported length after sparse edits."""

import argparse
import hashlib
from copy import deepcopy
from functools import cache
from pathlib import Path

import scipy
from derive_native_length_plateau import SLEEVE_SOURCE, sleeves
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from infer_received_sleeve_length import ruler_length
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from screen_unselected_sleeve_collisions import ROSTER
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import lengths, score
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_prefix import pack_prefix, unpack_prefix
from sewable.core.sleeve_record import pack_sleeves, unpack_sleeves


def fraction(rank, half, side):
    key = f"variable-sparse-sleeve-v1/{rank}/{half}/{side}".encode()
    u = int.from_bytes(hashlib.sha256(key).digest()[:6], "big") / 2**48
    return 0.15 + 0.70 * u


def scenarios(source, highs):
    yield "clean", source
    for side, name in enumerate(("left", "right")):
        altered = list(source)
        if altered[side] == 1:
            altered[side] = 1 + 0.5 * (highs[side] - 1)
            yield "insert_" + name, tuple(altered)
        else:
            altered[side] = 1.0
            yield "delete_" + name, tuple(altered)
            f = (source[side] - 1) / (highs[side] - 1)
            altered[side] = 1 + (f + (0.25 if f < 0.5 else -0.25)) * (highs[side] - 1)
            yield "shift_" + name, tuple(altered)


def evaluate(data, item, rank, private, prefix=False):
    gid = item["gid"]
    folder = data.joinpath(*gid.split("__"))
    design = folder / (folder.name + "_design_params.yaml")
    body = folder / (folder.name + "_body_measurements.yaml")
    if digest(design) != item["design"]:
        raise ValueError("Changed enrolled garment")
    public = deepcopy(load_yaml(design)["design"])
    del public["left"]["sleeve"]["length"]["v"]
    slots = [b["sleeve"]["connect_ruffle"] for b in (public["left"], public)]
    for slot in slots:
        del slot["v"]
    bounds = [s["range"] for s in slots]
    highs = [b[1] for b in bounds]

    @cache
    def cut(q, length, edit=False):
        cfg = deepcopy(public)
        cfg["left"]["sleeve"]["length"]["v"] = length
        for b, hi, v in zip((cfg["left"], cfg), highs, q, strict=True):
            b["sleeve"]["connect_ruffle"]["v"] = (
                min(hi, v + 0.05) if edit and v > 1 else v
            )
        return draft_design(gid, folder, cfg, body_file=body)

    @cache
    def inspect_receipt(received, length):
        doc = cut(received, length)
        pairs = lengths(doc)
        return ruler_length(doc, public, body), tuple(pairs[:, 0] / pairs[:, 1])

    @cache
    def grade(q, estimated, src, length):
        if estimated is None:
            return (0, None, None, None, None)
        out = [
            score(cut(q, estimated, edit), cut(src, length, edit))
            for edit in (False, True)
        ]
        return (
            int(
                all(ok and placed is not None and placed <= 3 for ok, _, placed in out)
            ),
            out[0][1],
            out[0][2],
            out[1][1],
            out[1][2],
        )

    rows = []
    for half in (0, 1):
        length = private[rank, half]
        active = [1 + fraction(rank, half, s) * (hi - 1) for s, hi in enumerate(highs)]
        for mask in ("00", "10", "01", "11"):
            src = tuple(
                v if m == "1" else 1.0 for m, v in zip(mask, active, strict=True)
            )
            packet = pack_sleeves(mask, src, bounds, bilateral_bits=7)
            decoded = unpack_sleeves(packet, bounds)
            if prefix:
                wire = pack_prefix(mask, src, bounds)
                if len(wire) != len(packet):
                    raise ValueError("Record size changed")
                revised = unpack_prefix(wire, bounds)
                if mask in ("11", "00") and revised != decoded:
                    raise ValueError("Control action changed")
            fixed = tuple(
                min(1.5, 1 + 0.75 * (hi - 1)) if m == "1" else 1.0
                for m, hi in zip(mask, highs, strict=True)
            )
            for damage, received in scenarios(src, highs):
                est, ratios = inspect_receipt(received, length)
                measured = tuple(
                    min(hi, max(1.0, q)) if m == "1" else 1.0
                    for m, hi, q in zip(mask, highs, ratios, strict=True)
                )
                policies = (
                    ("mask_fixed", fixed),
                    ("mask_ratio", measured),
                    ("packet", decoded),
                    ("exact_amount", src),
                )
                if prefix:
                    policies = (("prefix", revised),)
                for method, q in policies:
                    joint, rf, rp, ef, ep = grade(q, est, src, length)
                    rows.append(
                        {
                            "rank": rank,
                            "half": half,
                            "mask": mask,
                            "damage": damage,
                            "method": method,
                            "left": src[0],
                            "right": src[1],
                            "read_left": ratios[0],
                            "read_right": ratios[1],
                            "selected_left": q[0],
                            "selected_right": q[1],
                            "length": length,
                            "estimated": est,
                            "packet_bytes": len(packet)
                            if method in ("packet", "prefix")
                            else None,
                            "repair_flat_mm": rf,
                            "repair_placed_mm": rp,
                            "edit_flat_mm": ef,
                            "edit_placed_mm": ep,
                            "joint": joint,
                        }
                    )
    if len(rows) != (32 if prefix else 128):
        raise ValueError("Incomplete paired sparse commands")
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    if (
        digest(plan) != ROSTER
        or digest(Path(sleeves.__file__)) != SLEEVE_SOURCE
        or scipy.__version__ != "1.14.1"
    ):
        raise ValueError("Unexpected roster or drafting edition")
    a.out.mkdir(parents=True, exist_ok=True)
    rec = a.recovery / "scores.csv"
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "prefix": a.prefix,
            "cohort": ROSTER,
            "lengths": digest(rec),
            "edition": scipy.__version__,
            "seed": "variable-sparse-sleeve-v1",
        },
    )
    private = {}
    for row in table(rec):
        key = int(row["rank"]), int(row["half"])
        v = float(row["private"])
        if private.setdefault(key, v) != v:
            raise ValueError("Conflicting enrolled length")
    all_rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        path = a.out / f"rank_{rank}.csv"
        if not path.exists():
            atomic_table(path, evaluate(a.data, item, rank, private, a.prefix))
        all_rows.extend(table(path))
    atomic_table(a.out / "scores.csv", all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "recovery", "out"):
        p.add_argument(name, type=lambda s: Path(s).resolve())
    p.add_argument("--prefix", action="store_true")
    run(p.parse_args())
