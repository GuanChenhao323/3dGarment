"""Record seven anonymous sampled sleeve widths and the downstream scores for each candidate."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import yaml

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from measure_front_edit_disagreement import file_functions
from receive_flat_sleeve_sites import RATIOS, SITES, query_sites, response
from select_sleeve_width_sites import drape_adjustments, target_observations
from sleeve_candidate_width import candidate_geodesics
from test_transverse_sleeve_histories import contour_grader


def garment(a, rank, gid, work):
    folder = a.dataset.joinpath(*gid.split("__"))
    outputs, _ = file_functions(a, gid)
    grade = contour_grader(outputs, gid, folder)
    refs = {}
    targets = {}
    for i, r in enumerate(RATIOS):
        specs = outputs(r)
        path = work / f"cut_{i}.json"
        path.write_text(json.dumps(specs[0]))
        refs[r] = candidate_geodesics(
            path, work / f"mesh_{i}", folder.name, a.res, SITES
        )
        targets[r] = response(specs)
    pairs, _ = query_sites(refs, targets, SITES)
    pair_ids = "|".join(f"{RATIOS.index(r)}-{RATIOS.index(t)}" for r, t in pairs)
    offsets = drape_adjustments(a, gid, work)
    for truth, surface, repeat, actual in target_observations(
        a, gid, folder, work, None
    ):
        if surface != "draped":
            continue
        grades = [grade(r, truth) for r in RATIOS]
        for site in SITES:
            row = dict(
                rank=rank,
                truth=truth,
                repeat=repeat,
                site=site,
                measured_mm=actual[site],
                pairs=pair_ids,
            )
            for i, r in enumerate(RATIOS):
                flat = refs[r][site]
                t = (r - 1) / 0.2
                lo, hi = (q[site] for q in offsets)
                corrected = (
                    None if None in (lo, hi, flat) else flat + (1 - t) * lo + t * hi
                )
                row.update(
                    {
                        f"flat_{i}": flat,
                        f"draped_{i}": corrected,
                        f"repair_{i}": grades[i][0],
                        f"edit_{i}": grades[i][1],
                    }
                )
            yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "dataset", "config", "output"):
        p.add_argument(n, type=Path)
    p.add_argument("--cohort", choices=("original", "replication"), required=True)
    a = p.parse_args()
    a.drape_calibration = True
    a.references = a.root / "references"
    field = (
        "field_interior_replay"
        if a.cohort == "original"
        else "midpoint_replication/fields"
    )
    a.fields = a.root / field
    a.res = yaml.safe_load(a.config.read_text())["sim"]["config"]["resolution_scale"]
    reg = read(a.fields / "protocol.json")
    if (
        len(set(reg["cases"])) != 4
        or reg["config"] != digest(a.config)
        or reg["ratios"] != [1.05, 1.1, 1.15]
    ):
        raise ValueError("Changed garment or target roster")
    rows = []
    for i, g in enumerate(reg["cases"], 1):
        with TemporaryDirectory(dir=a.output.parent) as tmp:
            rows.extend(dict(cohort=a.cohort, **r) for r in garment(a, i, g, Path(tmp)))
    if len(rows) != 168:
        raise ValueError("Incomplete paired width measurements")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
