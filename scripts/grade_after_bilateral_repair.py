"""Replay frozen bilateral repairs, issue the same fullness edit, and grade native targets."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import yaml
from assets.bodies.body_params import BodyParameters
from check_native_edit_alternatives import frozen_geometry
from edit_repaired_cuff_fullness import (
    apply_width,
    circumference,
    joints,
    outline,
    redraft,
)
from repair_received_cuff_ring import paired_widths
from test_frozen_seam_memory import parsed
from test_seams_after_coordinate_repair import manifests

from sewable.gen.schema import text_to_pattern


def edit(cut, top, bottom, width):
    try:
        return apply_width(cut, top, bottom, width), ""
    except ValueError as exc:
        return cut, str(exc)


def repair_first(raw, top, bottom, wrist, estimate, method):
    if estimate is None:
        return raw, "" if method == "untouched" else "unidentified_fullness"
    target = max(wrist, estimate)
    if abs(circumference(raw, top, 1) - target) > 6:
        return edit(raw, top, bottom, target)
    return raw, ""


def band_edge_observations(cut, groups):
    widths = []
    for upper, _ in groups:
        for _, (name, i) in upper:
            panel = cut.panels[name]
            if len(panel.edges) != 4 or any(e.kind != "line" for e in panel.edges):
                return None
            widths.extend(2 * panel.edges[j].length() for j in (i, (i + 2) % 4))
    return widths


def band_edge_estimate(cut, groups):
    widths = band_edge_observations(cut, groups)
    return median(widths) if widths else None


def lower_ratio(cut, bottom):
    return circumference(cut, bottom, 0) / circumference(cut, bottom, 1)


def run(a):
    ids, predictions, paths = manifests(a.root, a.fresh, a.cohort)
    with (a.repair / "conditions.csv").open() as f:
        lookup = {
            (int(r["position"]), r["side"], r["rule"]): r
            for r in csv.DictReader(f)
            if r["with_floor"] == "1"
        }
    with (a.repair / "roster.csv").open() as f:
        selected = {
            int(r["position"]) for r in csv.DictReader(f) if r["included"] == "1"
        }
    if len(lookup) != 8 * len(selected):
        raise ValueError("Incomplete bilateral repair results")
    a.out.mkdir(exist_ok=False, parents=True)
    with (
        paths[0].open() as fc,
        paths[1].open() as fr,
        (a.out / "cases.csv").open("x", newline="") as f,
        (a.out / "targets.csv").open("x", newline="") as ledger,
    ):
        writer = None
        status = csv.writer(ledger)
        status.writerow(["position", "change", "available", "reason"])
        for pos, (rid, pred) in enumerate(zip(ids, predictions, strict=True), 1):
            cr, dr = json.loads(next(fc)), json.loads(next(fr))
            if not rid == cr["id"] == dr["id"]:
                raise ValueError("Frozen roster mismatch")
            if pos not in selected:
                continue
            parts = rid.split(":")[0].split("__")
            sid = parts[-1]
            folder = a.data.joinpath(*parts)
            body = BodyParameters(str(folder / (sid + "_body_measurements.yaml")))
            wrist = 10 * body["wrist"]
            design = yaml.safe_load(
                (folder / (sid + "_design_params.yaml")).read_text()
            )["design"]
            factor = design["sleeve"]["cuff"]["top_ruffle"]
            clean, raw = [
                text_to_pattern("{}", geometry_text=r["geometry_text"])[0]
                for r in (cr, dr)
            ]
            groups = [joints(raw, s) for s in ("left", "right")]
            estimates = paired_widths(raw, groups, parsed(pred), factor["v"])
            if a.opposite_edges:
                estimates["eight_measured"] = band_edge_estimate(raw, groups)
            goals = {}
            for c in (0.9, 1.1):
                if not factor["range"][0] <= factor["v"] * c <= factor["range"][1]:
                    status.writerow([pos, c, 0, "outside_native_range"])
                    continue
                try:
                    goals[c] = frozen_geometry(redraft(sid, body, design, c), raw)
                except ValueError as exc:
                    status.writerow([pos, c, 0, str(exc)])
                    continue
                status.writerow([pos, c, 1, ""])
            for hand, (top, bottom) in zip(("left", "right"), groups, strict=True):
                start = circumference(raw, top, 1)
                truth = circumference(clean, top, 1)
                names = {b[0] for _, b in top} | {s[0] for s, _ in bottom}
                for method, estimate in {"untouched": None, **estimates}.items():
                    repaired, reason = repair_first(
                        raw, top, bottom, wrist, estimate, method
                    )
                    width = circumference(repaired, top, 1)
                    if method not in ("untouched", "eight_measured"):
                        archived = lookup[pos, hand, method]
                        if (
                            abs(float(archived["final_error_mm"]) - abs(width - truth))
                            > 1e-8
                            or archived["abstention"] != reason
                            or abs(
                                float(archived["outline_after_mm"])
                                - outline(repaired, clean, names)
                            )
                            > 1e-8
                        ):
                            raise ValueError("Different first-stage repair action")
                    for c, goal in goals.items():
                        # The second-stage rule sees only its incoming cut, requested
                        # relative change and wrist, including when repair abstained.
                        out, failed = edit(repaired, top, bottom, max(wrist, width / c))
                        target = circumference(goal, top, 1)
                        row = {
                            "position": pos,
                            "side": hand,
                            "change": c,
                            "method": method,
                            "initial_error_mm": abs(start - truth),
                            "repair_error_mm": abs(width - truth),
                            "edit_error_mm": abs(circumference(out, top, 1) - target),
                            "edit_outline_mm": outline(out, goal, names),
                            "lower_ratio_error": abs(
                                lower_ratio(out, bottom) - lower_ratio(goal, bottom)
                            )
                            if bottom
                            else "",
                            "native_at_floor": int(abs(target - wrist) <= 0.01),
                            "repair_abstention": reason,
                            "edit_failure": failed,
                        }
                        if writer is None:
                            writer = csv.DictWriter(f, list(row))
                            writer.writeheader()
                        writer.writerow(row)
            f.flush()
            ledger.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "cohort", choices=("broad", "original", "replication", "fresh", "fresh-broad")
    )
    for field in ("root", "fresh", "data", "repair", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("--opposite-edges", action="store_true")
    run(p.parse_args())
