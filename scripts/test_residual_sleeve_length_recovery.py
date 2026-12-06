"""Recover off-grid sleeve settings from distinct receipts on the four-garment roster."""

import argparse
import hashlib
from functools import cache
from pathlib import Path

import scipy
from derive_native_length_plateau import SLEEVE_SOURCE, sleeves
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from infer_received_sleeve_length import fit_length, ruler_length
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from screen_unselected_sleeve_collisions import ROSTER
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import SIDES, score
from test_personalized_ambiguous_edits import settings
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_record import pack_unilateral_edit, unpack_unilateral_edit


def evaluate(data, item, rank):
    gid = item["gid"]
    folder = data.joinpath(*gid.split("__"))
    design = folder / (folder.name + "_design_params.yaml")
    body = folder / (folder.name + "_body_measurements.yaml")
    if digest(design) != item["design"]:
        raise ValueError("Changed enrolled design")
    cfg = load_yaml(design)["design"]
    slot = cfg["left"]["sleeve"]["length"]
    lo, hi = bounds = slot["range"]

    @cache
    def cut(state, value):
        return draft_design(gid, folder, settings(cfg, state, value))

    rows = []
    for half in range(2):
        token = hashlib.sha256(
            f"residual-native-length-v1:{gid}:{half}".encode()
        ).digest()
        jitter = (int.from_bytes(token[:6], "big") + 0.5) / 2**48
        private = lo + (hi - lo) * (half + jitter) / 2
        if any(abs(private - (lo + (hi - lo) * i / 8)) < 1e-12 for i in range(9)):
            raise ValueError("Off-grid draw overlaps the earlier test")
        for receipt in ("both", "plain"):
            doc = cut(receipt, private)
            scrubbed = settings(cfg, receipt, None)
            fit, diag = fit_length(doc, scrubbed, body, gid)
            ruler = ruler_length(doc, scrubbed, body)
            for side in SIDES:
                predicted, ed, quantized = unpack_unilateral_edit(
                    pack_unilateral_edit(side, 1, private, bounds), bounds
                )
                if (side, 1) != (predicted, ed):
                    raise ValueError(
                        "Byte did not retain the intended side and edition"
                    )
                for method, inferred in (
                    ("archive", slot["v"]),
                    ("ruler", ruler),
                    ("fit", fit),
                    ("byte", quantized),
                ):
                    row = {
                        "rank": rank,
                        "half": half,
                        "side": side,
                        "receipt": receipt,
                        "method": method,
                        "private": private,
                        "inferred": inferred,
                        "fit_drafts": diag["drafts"] if method == "fit" else None,
                        "fit_rms_mm": diag.get("fit_rms_mm")
                        if method == "fit"
                        else None,
                        "repair_flat_mm": None,
                        "repair_placed_mm": None,
                        "edit_flat_mm": None,
                        "edit_placed_mm": None,
                        "joint": 0,
                    }
                    if inferred is not None:
                        passed = True
                        for stage, prefix in (
                            (side, "repair"),
                            ("edit_" + side, "edit"),
                        ):
                            ok, flat, placed = score(
                                cut(stage, inferred), cut(stage, private)
                            )
                            row[prefix + "_flat_mm"] = flat
                            row[prefix + "_placed_mm"] = placed
                            passed &= bool(ok and placed is not None and placed <= 3)
                        row["joint"] = int(passed)
                    rows.append(row)
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    if (
        digest(plan) != ROSTER
        or scipy.__version__ != "1.14.1"
        or digest(Path(sleeves.__file__)) != SLEEVE_SOURCE
    ):
        raise ValueError("Incorrect roster or compiler")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "cohort": ROSTER,
            "source": SLEEVE_SOURCE,
            "rule": "All four garments. Two hash-stratified unseen lengths, both substituted receipts, both intended sides. Given source edition, substituted receipt type and intended side. Compare old nominal, frozen ruler, frozen pattern fit and an authored full-range byte. Report all 32 commands per method including abstentions.",
        },
    )
    rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        dest = a.out / f"rank_{rank}.csv"
        if not dest.exists():
            atomic_table(dest, evaluate(a.data, item, rank))
        rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "cohort", "out"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
