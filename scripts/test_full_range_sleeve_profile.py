"""Project a measured sleeve profile onto the continuous receiver response and grade the written edit."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from compare_sleeve_width_profiles import RATIOS, SITES, closest
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from measure_front_edit_disagreement import file_functions
from resolve_plain_sleeve_reach import table
from sleeve_candidate_width import candidate_geodesics
from sleeve_query_geometry import rounded
from test_transverse_sleeve_histories import contour_grader


def project(reading, nodes, profiles):
    fits = []
    for idx, (left, right) in enumerate(zip(profiles, profiles[1:])):
        direction = [h - l for l, h in zip(left, right, strict=True)]
        norm = sum(v * v for v in direction)
        if norm < 1e-14:
            t = 0.0
        else:
            t = max(
                0,
                min(
                    1,
                    sum(
                        d * (v - l)
                        for d, v, l in zip(direction, reading, left, strict=True)
                    )
                    / norm,
                ),
            )
        loss = sum(
            (l + t * d - v) ** 2
            for l, d, v in zip(left, direction, reading, strict=True)
        )
        value = nodes[idx] + t * (nodes[idx + 1] - nodes[idx])
        fits.append((loss, value))
        if norm < 1e-14:
            fits.append((loss, nodes[idx + 1]))
    loss, value = min(fits)
    if any(
        abs(other_loss - loss) <= 1e-8 and abs(other_value - value) > 1e-8
        for other_loss, other_value in fits
    ):
        return None
    return value


def extend(a, observations, outputs, work, gid):
    nodes = (1.0, *RATIOS, 1.2)
    refs = {}
    for r in (1.0, 1.2):
        path = work / f"candidate_{r}.json"
        path.write_text(json.dumps(outputs(r)[0]))
        refs[r] = candidate_geodesics(
            path, work / f"panel_{r}", gid.split("__")[-1], a.res, SITES
        )
    profiles = {r: [] for r in nodes}
    flat = {r: [] for r in nodes}
    for site in SITES:
        group = [x for x in observations if float(x["site"]) == site]
        if len(group) != 6:
            raise ValueError("Expected six observations per station")
        keys = [
            f"{method}_{i}" for method in ("flat", "draped") for i in range(len(RATIOS))
        ]
        if any(any(x[k] != group[0][k] for k in keys) for x in group):
            raise ValueError("Candidate changed with the target")
        anchor = group[0]
        diff = [
            float(anchor[f"draped_{i}"]) - float(anchor[f"flat_{i}"])
            for i in range(len(RATIOS))
        ]
        slope = (diff[-1] - diff[0]) / (RATIOS[-1] - RATIOS[0])
        for i, r in enumerate(RATIOS):
            if abs(diff[0] + slope * (r - RATIOS[0]) - diff[i]) > 1e-7:
                raise ValueError(
                    "Endpoint offset does not reproduce the archived calibration"
                )
            profiles[r].append(float(anchor[f"draped_{i}"]))
            flat[r].append(float(anchor[f"flat_{i}"]))
        for r in refs:
            flat[r].append(refs[r][site])
            profiles[r].append(refs[r][site] + diff[0] + slope * (r - RATIOS[0]))
    return nodes, [profiles[r] for r in nodes], [flat[r] for r in nodes]


def score(a, rank, gid, observations, controls):
    folder = a.dataset.joinpath(*gid.split("__"))
    outputs, _ = file_functions(a, gid)
    grade = contour_grader(outputs, gid, folder)
    with TemporaryDirectory(dir=a.output.parent) as td:
        nodes, profiles, _ = extend(a, observations, outputs, Path(td), gid)
    for truth in (1.05, 1.1, 1.15):
        for repeat in (0, 1):
            group = {
                float(r["site"]): r
                for r in observations
                if float(r["truth"]) == truth and int(r["repeat"]) == repeat
            }
            if set(group) != set(SITES):
                raise ValueError("Incomplete observed width profile")
            reading = [rounded(float(group[s]["measured_mm"]), 5) for s in SITES]
            for name in ("five", "seven", "continuous", "continuous_proximal"):
                if name in ("five", "seven"):
                    menu, refs = (
                        (nodes[1:-1], profiles[1:-1])
                        if name == "five"
                        else (nodes, profiles)
                    )
                    ix, _ = closest(reading, refs, False)
                    choice = menu[ix] if ix is not None else None
                elif name == "continuous":
                    choice = project(reading, nodes, profiles)
                else:
                    choice = project(reading[:1], nodes, [p[:1] for p in profiles])
                rep, edit = grade(choice, truth)
                if name == "five":
                    old = controls[rank, truth, repeat]
                    if choice != (
                        float(old["choice"]) if old["choice"] else None
                    ) or rep * edit != int(old["joint"]):
                        raise ValueError("Five-ratio file outcome changed")
                yield dict(
                    cohort=a.cohort,
                    rank=rank,
                    truth=truth,
                    repeat=repeat,
                    method=name,
                    tapes=1 if name == "continuous_proximal" else 7,
                    choice=choice,
                    repair=rep,
                    edit=edit,
                    joint=rep * edit,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "dataset", "config", "reports", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--cohort", choices=("original", "replication"), required=True)
    a = p.parse_args()
    a.references = a.root / "references"
    a.fields = a.root / (
        "field_interior_replay"
        if a.cohort == "original"
        else "midpoint_replication/fields"
    )
    cfg = read(a.fields / "protocol.json")
    if (
        cfg["config"] != digest(a.config)
        or cfg["ratios"] != [1.05, 1.1, 1.15]
        or len(set(cfg["cases"])) != 4
    ):
        raise ValueError("Different registered targets")
    a.res = yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"]
    bank = defaultdict(list)
    for r in table(a.reports / f"cap_site_bank_{a.cohort}.csv"):
        bank[int(r["rank"])].append(r)
    controls = {
        (int(r["rank"]), float(r["truth"]), int(r["repeat"])): r
        for r in table(a.reports / "cap_width_profile_five.csv")
        if r["cohort"] == a.cohort
        and r["model"] == "draped"
        and r["step"] == "5"
        and r["method"] == "absolute"
    }
    result = [
        row
        for rank, gid in enumerate(cfg["cases"], 1)
        for row in score(a, rank, gid, bank[rank], controls)
    ]
    if len(result) != 96:
        raise ValueError("Incomplete full-range comparison")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, result[0])
        w.writeheader()
        w.writerows(result)
