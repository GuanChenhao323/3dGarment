"""Replay every failed exact-source repair or continuation and isolate the failed CAD check."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from bound_pattern_contour_distance import contour_bounds
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from test_paired_archive_histories import gate, lengths
from test_three_sleeve_actions import measure

from sewable.core.pattern import load_garmentcode


def grade(doc, target):
    geom = load_garmentcode(doc)
    bounds = contour_bounds(geom, target)
    seam = measure(doc, target, 1)
    return {
        "cap_mm": seam["max_cap_error_mm"],
        "lost_joins": seam["lost_joins"],
        "contour_lower_mm": bounds["low"],
        "contour_upper_mm": bounds["high"],
        "passed": int(bounds["within"] and seam["cap_and_joins"]),
    }


def trace(dataset, study, scores, work):
    cases = read(study / "registration.json")["cases"]
    with scores.open(newline="") as f:
        supplied = [r for r in csv.DictReader(f) if r["method"] == "supplied"]
    if len(supplied) != 4 * len(cases):
        raise ValueError("Missing exact-source controls")
    for row in supplied:
        if int(row["joint"]):
            continue
        rank = int(row["rank"])
        c = cases[rank - 1]
        gid = c["gid"]
        folder = dataset.joinpath(*gid.split("__"))
        stem = folder.name
        if any(
            digest(folder / (stem + end)) != c[k]
            for k, end in (
                ("design", "_design_params.yaml"),
                ("spec", "_specification.json"),
            )
        ):
            raise ValueError("Registered design changed")
        ratio = {"plain": 1.0, "gather": c["truth"]}
        q = ratio[row["history"]]
        arm = (
            10
            * yaml.safe_load((folder / (stem + "_body_measurements.yaml")).read_text())[
                "body"
            ]["arm_length"]
        )
        source = native_spec(gid, folder, q)
        before = load_garmentcode(source)
        future = load_garmentcode(native_spec(gid, folder, 1.1 * q))
        with TemporaryDirectory(dir=work) as td:
            w = Path(td)
            inc = w / "receipt.json"
            inc.write_text(json.dumps(native_spec(gid, folder, ratio[row["receipt"]])))
            actual = gate(q, lengths(load_garmentcode(read(inc))))
            repaired = inc
            if actual is not None:
                repaired = w / "repaired.json"
                edit_file(
                    inc, repaired, arm, actual, absolute=True, program_bounds=True
                )
            orig = w / "native.json"
            orig.write_text(json.dumps(source))
            results = {"repair": grade(read(repaired), before)}
            for name, cad, factor, absolute, bounded in (
                ("reopened", repaired, 1.1, False, False),
                ("reopened_bounded", repaired, 1.1, False, True),
                ("direct_composed", inc, 1.1 * q, True, True),
                ("native_reopened", orig, 1.1, False, False),
            ):
                target = w / (name + ".json")
                edit_file(
                    cad, target, arm, factor, absolute=absolute, program_bounds=bounded
                )
                results[name] = grade(read(target), future)
            if results["repair"]["passed"] != int(row["repair"]) or results["reopened"][
                "passed"
            ] != int(row["edit"]):
                raise ValueError("Frozen scores did not replay")
            for name, values in results.items():
                yield {
                    "rank": rank,
                    "history": row["history"],
                    "receipt": row["receipt"],
                    "stage": name,
                    **values,
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "scores", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    rows = list(trace(a.dataset, a.study, a.scores, a.out.parent))
    with a.out.open("x", newline="") as f:
        writer = csv.DictWriter(
            f,
            [
                "rank",
                "history",
                "receipt",
                "stage",
                "cap_mm",
                "lost_joins",
                "contour_lower_mm",
                "contour_upper_mm",
                "passed",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
