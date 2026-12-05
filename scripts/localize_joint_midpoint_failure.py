"""Localize a frozen-label failure on the unchanged, older-edition right-gather receipt."""

import argparse
from functools import cache
from pathlib import Path

import numpy as np
import scipy
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import ratio, score
from test_external_sleeve_mounts import placed_boundary
from test_paired_release_grading import comparable
from test_personalized_ambiguous_edits import settings
from test_published_single_gather_edits import atomic_table

from sewable.core.pattern import load_garmentcode
from sewable.core.sleeve_record import pack_unilateral_edit, unpack_unilateral_edit


def run(a):
    plan = a.cohort / "protocol.json"
    trial = read(a.challenge / "protocol.json")
    library = a.library / "scores.csv"
    if (
        trial["cohort"] != digest(plan)
        or trial["library"] != digest(library)
        or scipy.__version__ != "1.14.1"
    ):
        raise ValueError("Wrong cohort, trained dictionary or source edition")
    item = read(plan)["roster"][trial["rank"] - 1]
    gid = item["gid"]
    f = a.data.joinpath(*gid.split("__"))
    src = f / (f.name + "_design_params.yaml")
    if digest(src) != item["design"]:
        raise ValueError("Changed source")
    cfg = load_yaml(src)["design"]
    failures = [
        r
        for r in table(a.challenge / "scores.csv")
        if r["method"] == "nearest"
        and r["source_edition"] == "1"
        and r["side"] == "right"
        and r["joint"] == "0"
    ]
    case = max(failures, key=lambda r: float(r["edit_mm"]))
    row = next(r for r in table(library) if r["label"] == case["label"])
    if (row["representative_side"], row["representative_edition"]) != ("right", "1"):
        raise ValueError("The frozen response changed side or source edition")
    length = float(case["length"])
    bounds = cfg["left"]["sleeve"]["length"]["range"]
    quant = unpack_unilateral_edit(
        pack_unilateral_edit("right", 1, length, bounds), bounds
    )[2]

    @cache
    def draft(value, state):
        return draft_design(gid, f, settings(cfg, state, value))

    output = []
    for stage, state in (("repair", "right"), ("edit", "edit_right")):
        target = draft(length, state)
        b = load_garmentcode(target)
        truth = np.exp(ratio(target))
        for method, value in (
            ("nearest", float(row["representative_length"])),
            ("uniform", quant),
        ):
            doc = draft(value, state)
            _, _, mm = score(doc, target)
            if method == "nearest" and not np.isclose(
                mm, float(case[stage + "_mm"]), atol=1e-8, rtol=0
            ):
                raise ValueError("Different native failure")
            c = load_garmentcode(doc)
            if not comparable(b, c):
                raise ValueError("Changed panel topology")
            q = np.exp(ratio(doc))
            for n, panel in b.panels.items():
                points = placed_boundary(panel)
                dist = np.linalg.norm(placed_boundary(c.panels[n]) - points, axis=1)
                output.append(
                    {
                        "interval": case["interval"],
                        "method": method,
                        "stage": stage,
                        "panel": n,
                        "max_mm": float(dist.max()),
                        "whole_mm": mm,
                        "left_ratio_delta": float(q[0] - truth[0]),
                        "right_ratio_delta": float(q[1] - truth[1]),
                    }
                )
    a.out.mkdir(parents=True, exist_ok=True)
    atomic_table(a.out / "scores.csv", output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for s in ("data", "cohort", "library", "challenge", "out"):
        p.add_argument(s, type=Path)
    run(p.parse_args())
