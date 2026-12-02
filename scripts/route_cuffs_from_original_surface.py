"""Select a cuff edit using the released pre-edit drape, scoring the other cold start."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import igl
import numpy as np
import trimesh
from score_cuff_body_frame import sample_arc
from test_frozen_seam_memory import sha
from trace_mirror_drape_changes import curves


def run(root, fresh, dataset):
    reg = json.loads((root / "protocol.json").read_bytes())
    if sha(fresh / "protocol.json") != reg["source"]:
        raise ValueError("Registration changed")
    ids = json.loads((fresh / "protocol.json").read_bytes())["ids"]
    with (root / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    failed = {int(r["rank"]) for r in rows if r["failure"]}
    if failed != {32} or not all(
        r["arm"] in ("interval", "interval_repeat") for r in rows if r["failure"]
    ):
        raise ValueError("Different candidate availability")
    ranks = [i for i in reg["ranks"] if i not in failed]
    surfaces = {}
    for rank in ranks:
        parts = ids[rank - 1].split(":")[0].split("__")
        mesh = trimesh.load(
            dataset.joinpath(*parts, parts[-1] + "_sim.ply"),
            process=False,
            force="mesh",
        )
        surfaces[rank] = np.array(mesh.vertices) * 10, np.array(mesh.faces)
    for i, rank in enumerate(ranks):
        folds = [
            ("interval", "interval_mirror"),
            ("interval_repeat", "interval_mirror_repeat"),
        ]
        probes = {}
        for arm in folds[0] + folds[1]:
            joined = curves(root / str(rank), arm)
            if len(joined) != 4:
                raise ValueError("Missing upper seam")
            probes[arm] = np.concatenate(
                [sample_arc(pair[1]) for pair in joined.values()]
            )
        for fold, candidates in enumerate(folds):
            for observation, donor in (
                ("original", rank),
                ("shuffled", ranks[(i + 1) % len(ranks)]),
            ):
                costs = [
                    np.sqrt(
                        igl.point_mesh_squared_distance(probes[a], *surfaces[donor])[0]
                    ).mean()
                    for a in candidates
                ]
                choice = int(costs[1] < costs[0])
                scorer = folds[1 - fold]
                selected = {}
                for arm in scorer:
                    paired = [
                        r
                        for r in rows
                        if int(r["rank"]) == rank
                        and r["seam"] == "upper"
                        and r["arm"] == arm
                    ]
                    if (
                        len(paired) != 8
                        or len({(r["reference"], r["side"], r["half"]) for r in paired})
                        != 8
                    ):
                        raise ValueError("Incomplete held-out score")
                    selected[arm] = mean(float(r["curve_mm"]) for r in paired)
                yield {
                    "rank": rank,
                    "fold": fold + 1,
                    "observation": observation,
                    "donor": donor,
                    "cost_base_mm": costs[0],
                    "cost_mirror_mm": costs[1],
                    "choose_mirror": choice,
                    "baseline_mm": selected[scorer[0]],
                    "mirror_mm": selected[scorer[1]],
                    "chosen_mm": selected[scorer[choice]],
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "fresh", "dataset", "output"):
        p.add_argument(field, type=Path)
    a = p.parse_args()
    rows = list(run(a.root, a.fresh, a.dataset))
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
