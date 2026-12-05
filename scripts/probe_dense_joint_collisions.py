"""Seek an executable pairwise lower bound for unsettled message budgets on a fixed receipt."""

import argparse
import json
import os
import subprocess
import sys
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from bound_joint_native_messages import clique_and_cover, refine_bounds, signature, wide
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_personalized_length_collision import canonical, observed_doc
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_joint_native_handoff import EDITIONS, SLEEVE_SOURCE, sleeves
from test_personalized_ambiguous_edits import settings
from test_published_single_gather_edits import atomic_table


def worker(a):
    if (
        scipy.__version__ != EDITIONS[a.edition]
        or digest(Path(sleeves.__file__)) != SLEEVE_SOURCE
    ):
        raise ValueError("Wrong native sleeve program or edition")
    cfg = load_yaml(a.folder / (a.folder.name + "_design_params.yaml"))["design"]
    xs = read(a.values)
    if a.edition == 1:
        common = None
        for v in xs:
            doc = draft_design(a.gid, a.folder, settings(cfg, "both", v))
            obs = canonical(observed_doc(doc, True))
            if common is not None and obs != common:
                raise ValueError("The challenge changes the incoming file")
            common = obs
    records = []
    for side, values in (("right", xs), ("left", xs[:1])):
        for v in values:
            docs = [
                draft_design(a.gid, a.folder, settings(cfg, state, v))
                for state in (side, "edit_" + side)
            ]
            records.append([a.edition, side, v, docs])
    a.output.write_text(json.dumps(records, allow_nan=False))


def run(a):
    plan = a.cohort / "protocol.json"
    trial = read(a.baseline / "protocol.json")
    scorefile = a.baseline / "scores.csv"
    if trial["cohort"] != digest(plan) or trial["rank"] != 5:
        raise ValueError("Expected the original follow-up rank-five case")
    item = read(plan)["roster"][4]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    if digest(folder / (folder.name + "_design_params.yaml")) != item["design"]:
        raise ValueError("Changed public design")
    rows = table(scorefile)
    grid = sorted({float(r["length"]) for r in rows})
    if len(rows) != 68 or len(grid) != 17:
        raise ValueError("Expected the registered coarse grid")
    # Both editions lost the last nine midpoint intervals. Sample this span at
    # approximately six-millimeter response spacing, with a second staggered phase.
    unit = np.linspace(0, 1, 16)
    shifted = unit[1:-1] + (1 - unit[1:-1]) / 240
    xs = sorted(
        {
            grid[0],
            grid[-1],
            *(
                grid[7] + float(u) * (grid[-1] - grid[7])
                for u in [*unit[:-1], *shifted]
            ),
        }
    )
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "cohort": digest(plan),
            "baseline": digest(scorefile),
            "rank": 5,
            "lengths": len(xs),
            "scope": "retrospective incompatibility search. Both source editions and two unilateral sides; all protected lengths share the old-edition both-gather receipt, checked on every sampled setting. Every selected pair requires different topology or more than 6 mm in a corresponding placed boundary.",
        },
    )
    if (a.out / "scores.csv").exists():
        return
    records = []
    with TemporaryDirectory(dir=a.out) as td:
        path = Path(td)
        values, output = path / "settings.json", path / "cuts.json"
        values.write_text(json.dumps(xs))
        for ed in range(2):
            env = os.environ.copy()
            if ed:
                env["PYTHONPATH"] = str(a.overlay) + os.pathsep + env["PYTHONPATH"]
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "worker",
                    gid,
                    folder,
                    values,
                    str(ed),
                    output,
                ],
                env=env,
                check=True,
            )
            records.extend(read(output))
    docs = [tuple(signature(d) for d in item[3]) for item in records]
    n = len(docs)
    edges = [set() for _ in docs]
    gaps = {}
    for i, j in combinations(range(n), 2):
        gap = wide(docs[i][0], docs[j][0], docs[i][1], docs[j][1])
        gaps[i, j] = gap
        if gap > 6:
            edges[i].add(j)
            edges[j].add(i)
    # Singleton covers are sufficient here: only the incompatibility witness is reported.
    singleton = [{i} for i in range(n)]
    clique, cover = clique_and_cover(edges, singleton)
    clique, _ = refine_bounds(edges, singleton, clique, cover)
    pairs = []
    for i, j in combinations(sorted(clique), 2):
        gap = gaps[i, j]
        if gap <= 6:
            raise ValueError("Invalid pair in the proposed certificate")
        pairs.append(
            {
                "a": i,
                "b": j,
                "topology": int(not np.isfinite(gap)),
                "gap_mm": gap if np.isfinite(gap) else None,
            }
        )
    atomic_table(a.out / "pairs.csv", pairs)
    atomic_table(
        a.out / "scores.csv",
        [
            {
                "id": i,
                "edition": ed,
                "side": side,
                "length": v,
                "selected": int(i in clique),
                "lower_symbols": len(clique),
            }
            for i, (ed, side, v, _) in enumerate(records)
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    t = sub.add_parser("trial")
    for n in ("data", "cohort", "baseline", "overlay", "out"):
        t.add_argument(n, type=Path)
    w = sub.add_parser("worker")
    w.add_argument("gid")
    w.add_argument("folder", type=Path)
    w.add_argument("values", type=Path)
    w.add_argument("edition", type=int)
    w.add_argument("output", type=Path)
    a = p.parse_args()
    if a.action == "trial":
        run(a)
    else:
        worker(a)
