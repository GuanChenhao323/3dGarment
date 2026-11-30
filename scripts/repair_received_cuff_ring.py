"""Apply nominal and wrist-aware cuff constraints to existing frozen noisy paper patterns."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import yaml
from assets.bodies.body_params import BodyParameters
from check_wrist_limited_seams import original_roster
from edit_repaired_cuff_fullness import (
    apply_width,
    circumference,
    cuff_roster,
    joints,
    model_ratio,
    outline,
)
from test_frozen_seam_memory import parsed
from test_seams_after_coordinate_repair import manifests

from sewable.gen.schema import text_to_pattern


def model_width(raw, top, model):
    try:
        return circumference(raw, top, 0) / model_ratio(model, top)
    except ValueError:
        return None


def paired_widths(raw, groups, model, nominal):
    halves = [2 * raw.edge(b).length() for top, _ in groups for _, b in top]
    predicted = [model_width(raw, top, model) for top, _ in groups]
    declared = [circumference(raw, top, 0) / nominal for top, _ in groups]
    return {
        "four_measured": median(halves),
        "two_predicted": median(predicted) if None not in predicted else None,
        "mixed_model": median(halves + predicted) if None not in predicted else None,
        "mixed_declared": median(halves + declared),
    }


def run(a):
    ids, preds, paths = manifests(a.root, a.fresh, a.cohort)
    if a.cohort in ("original", "broad"):
        ranks = dict(original_roster(a.root))
    else:
        ranks = cuff_roster(a.cohort, a.fresh)
    a.out.mkdir(exist_ok=False, parents=True)
    with (
        paths[0].open() as fc,
        paths[1].open() as fd,
        (a.out / "conditions.csv").open("x", newline="") as f,
        (a.out / "roster.csv").open("x", newline="") as ledger,
    ):
        writer = None
        status = csv.writer(ledger)
        status.writerow(["position", "included", "reason"])
        for rank, (rid, pred) in enumerate(zip(ids, preds, strict=True), 1):
            cr, dr = json.loads(next(fc)), json.loads(next(fd))
            if rid != cr["id"] or rid != dr["id"]:
                raise ValueError("Unmatched records")
            if rank not in ranks:
                continue
            parts = rid.split(":")[0].split("__")
            folder = a.data.joinpath(*parts)
            sid = parts[-1]
            design = yaml.safe_load(
                (folder / (sid + "_design_params.yaml")).read_text()
            )["design"]
            if design["left"]["enable_asym"]["v"]:
                status.writerow([rank, 0, "asymmetric"])
                continue
            wrist = (
                10
                * BodyParameters(str(folder / (sid + "_body_measurements.yaml")))[
                    "wrist"
                ]
            )
            nominal = design["sleeve"]["cuff"]["top_ruffle"]["v"]
            clean, raw = [
                text_to_pattern("{}", geometry_text=row["geometry_text"])[0]
                for row in (cr, dr)
            ]
            try:
                groups = [joints(raw, side) for side in ("left", "right")]
            except ValueError as exc:
                status.writerow([rank, 0, str(exc)])
                continue
            status.writerow([rank, 1, ""])
            model = parsed(pred)
            pooled = paired_widths(raw, groups, model, nominal) if a.bilateral else {}
            for hand, (top, low) in zip(("left", "right"), groups, strict=True):
                width = circumference(raw, top, 1)
                length = circumference(raw, top, 0)
                truth = circumference(clean, top, 1)
                names = {b[0] for _, b in top} | {s[0] for s, _ in low}
                targets = pooled or {
                    "equal": length,
                    "model": model_width(raw, top, model),
                    "declared": length / nominal,
                    "measured": width,
                }
                for rule, estimate in targets.items():
                    for guarded in (False, True):
                        cut = raw
                        flagged = False
                        reason = "" if estimate is not None else "unidentified_fullness"
                        if estimate is not None:
                            target = estimate
                            if guarded:
                                target = max(wrist, target)
                            flagged = abs(width - target) > 6
                            if flagged:
                                try:
                                    cut = apply_width(raw, top, low, target)
                                except ValueError as exc:
                                    reason = str(exc)
                        after = abs(circumference(cut, top, 1) - truth)
                        row = {
                            "position": rank,
                            "side": hand,
                            "rule": rule,
                            "with_floor": int(guarded),
                            "abstention": reason,
                            "flagged": int(flagged),
                            "initial_error_mm": abs(width - truth),
                            "final_error_mm": after,
                            "outline_before_mm": outline(raw, clean, names),
                            "outline_after_mm": outline(cut, clean, names),
                        }
                        if writer is None:
                            writer = csv.DictWriter(f, list(row))
                            writer.writeheader()
                        writer.writerow(row)
            f.flush()
            ledger.flush()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "cohort", choices=["original", "broad", "replication", "fresh", "fresh-broad"]
    )
    for field in ("root", "fresh", "data", "out"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--bilateral", action="store_true")
    run(cli.parse_args())
