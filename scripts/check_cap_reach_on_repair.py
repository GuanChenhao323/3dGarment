"""Test legal sleeve-reach bounds and a rounded plain reference at supplied off-grid fullness."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from fit_whole_sleeve_opening import opening
from probe_cap_anchor_ambiguity import max_difference
from probe_program_cap_ambiguity import canonical
from score_continuous_fullness_edits import editing_functions
from test_three_sleeve_actions import measure
from transfer_sleeve_witnesses import cap_edges

from sewable.core.pattern import load_garmentcode


def score(src, target):
    q = measure(src, target, 1.0)
    error = max_difference(load_garmentcode(src), target)
    return error, int(q["cap_and_joins"] and error <= 3.0)


def evaluate(a, gid, control):
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    ex, target, _ = editing_functions(a, gid)
    source = ex(1.2)[0]
    raw = load_garmentcode(source)
    caps = list(cap_edges(canonical(raw)).values())
    torso = {t[0] for s, t in caps}
    right = "right_sleeve_f"
    ref = target(1.0)
    fit = opening(ref, right, torso, arm)
    value = (
        None
        if fit is None
        else round(abs(ref.panels[right].vertices[fit["near"], 0] - fit["hem_x"]))
    )
    for r in control:
        ratio = float(r["ratio"])
        for mode in ("original", "legal", "reference"):
            with TemporaryDirectory(dir=a.output.parent) as d:
                incoming, file, edited = [
                    Path(d) / name
                    for name in ("incoming.json", "repaired.json", "edited.json")
                ]
                incoming.write_text(json.dumps(source, allow_nan=False))
                details = edit_file(
                    incoming,
                    file,
                    arm,
                    ratio,
                    absolute=True,
                    program_bounds=mode != "original",
                    plain_reach_mm=value if mode == "reference" else None,
                )
                repair_mm, repair = score(read(file), target(ratio))
                if mode == "original" and (
                    repair != int(r["repair"])
                    or abs(repair_mm - float(r["repair_boundary_mm"])) > 1e-6
                ):
                    raise ValueError("Base editor failed frozen off-grid repair replay")
                edit_file(file, edited, arm, 1.1)
                edit_mm, edit = score(read(edited), target(1.1 * ratio))
            widths = [
                v["interval_mm"][1] - v["interval_mm"][0] for v in details.values()
            ]
            yield {
                "ratio": ratio,
                "method": mode,
                "clamped_panels": sum(v["clamped"] for v in details.values()),
                "max_interval_mm": max(widths, default=0.0),
                "reference_mm": value if mode == "reference" else "",
                "repair_boundary_mm": repair_mm,
                "edit_boundary_mm": edit_mm,
                "repair": repair,
                "edit": edit,
                "joint": repair * edit,
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "baseline", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    a.references = a.root / "references"
    with a.baseline.open() as f:
        original = [r for r in csv.DictReader(f) if r["supplied"] == "1"]
    rows = []
    for cohort, d in (
        ("original", "field_interior_replay"),
        ("replication", "midpoint_replication/fields"),
    ):
        a.fields = a.root / d
        for rank, gid in enumerate(read(a.fields / "protocol.json")["cases"], 1):
            control = [
                r
                for r in original
                if r["cohort"] == cohort and int(r["design"]) == rank
            ]
            if sorted(float(r["ratio"]) for r in control) != [
                1.025,
                1.075,
                1.125,
                1.175,
            ]:
                raise ValueError("Different off-grid settings")
            rows.extend(
                dict(cohort=cohort, design=rank, **r) for r in evaluate(a, gid, control)
            )
    if len(rows) != 96:
        raise ValueError("Incomplete reach comparison")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
