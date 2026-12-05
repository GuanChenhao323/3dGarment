"""Replay the exact declared program to test if a numeric environment recovers released stitches."""

import argparse
import importlib.metadata
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
from audit_native_version_topology import incident
from audit_published_sleeve_substitutions import NAMES
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from test_mixed_missing_gathers import prepare_actions
from test_paired_release_grading import comparable
from test_published_single_gather_edits import atomic_table, metric

from sewable.core.pattern import load_garmentcode


def contacts(p):
    tracks = defaultdict(float)
    for s in p.stitches:
        for u, v in ((s.a, s.b), (s.b, s.a)):
            if u[0] not in NAMES or v[0] in NAMES:
                continue
            e = p.edge(u)
            points = np.array([e.point(t) for t in np.linspace(0, 1, 65)])
            tracks[u[0], v[0]] += float(
                np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
            )
    return tracks


def run(a):
    plan = a.cohort / "protocol.json"
    if scipy.__version__ != a.version or np.__version__ != "1.26.4":
        raise ValueError("Unexpected numerical environment")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "source": digest(plan),
            "code": digest(Path(__file__)),
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "curves": importlib.metadata.version("svgpathtools"),
            "amount": "exact published parameters",
            "contact": "named sleeve-to-other-panel pair; length in mm approximated by 64 segments per native edge",
        },
    )
    rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        act = prepare_actions(a.data, item)
        native = act.draft(act.declared)
        source, base = map(load_garmentcode, (act.source, native))
        x, y = contacts(source), contacts(base)
        removed = x.keys() - y.keys()
        added = y.keys() - x.keys()
        score = metric(native, act.source)
        rows.append(
            {
                "rank": rank,
                "version": a.version,
                "same_topology": int(comparable(source, base)),
                "same_sleeve_addresses": int(incident(source) == incident(base)),
                "missing_partners": len(removed),
                "extra_partners": len(added),
                "missing_track_mm": sum(x[k] for k in removed),
                "extra_track_mm": sum(y[k] for k in added),
                "native_repair_within": score["full"],
                "release_relative_edit_available": int(act.target is not None),
                "sleeve_mm": score["sleeve_mm"],
                "other_mm": score["other_mm"],
            }
        )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("version")
    run(p.parse_args())
