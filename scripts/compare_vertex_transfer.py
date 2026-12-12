"""Cross-image comparisons of shared-vertex systems with position-only equality projection."""

import argparse
from pathlib import Path

import numpy as np
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_stitch_program import digest, read, record_json
from replay_vertex_t2 import OUTCOMES
from score_joint_runs import effect
from seam_fragments import signature
from solve_shared_lengths import groups
from summarize_visual_mates import interval, write

VIEWS = ("cells", "projected")
SYSTEMS = (
    ("paired", "raw"),
    ("paired", "equal"),
    ("paired", "program"),
    ("measured_direct", "measured"),
    ("measured_direct", "program"),
    ("direct", "equal"),
    ("direct", "program"),
)
TESTS = [("projected", m, k, "cells", m, k) for m, k in SYSTEMS] + [
    (v, m, "program", v, "paired", "equal")
    for v in VIEWS
    for m in ("paired", "direct", "measured_direct")
]


def pack(a, b):
    if a["rank"] != b["rank"] or a["unseen"] != b["unseen"]:
        raise ValueError("Unpaired design")
    row = {"rank": a["rank"], "unseen": a["unseen"]}
    for label, r in zip(VIEWS, (a, b), strict=True):
        row[label] = {}
        for key in SYSTEMS:
            m, k = key
            v = r[m][k]
            if (
                not 0
                <= v["verified"]
                <= v["strict"]
                <= v["independent"]
                <= v["valid"]
                <= 1
            ):
                raise ValueError("Invalid endpoints")
            row[label][key] = [
                v[j] / (1e6 if j.endswith("_ppm") else 1) for j in OUTCOMES
            ]
    return row


def summarize(rows):
    result = []
    for tag, g in groups(rows):
        for u, a, p, v, b, q in TESTS:
            delta = np.array([r[u][a, p] for r in g]) - np.array(
                [r[v][b, q] for r in g]
            )
            for j, z, ci in zip(OUTCOMES, delta.T, interval(delta), strict=True):
                result.append(
                    {
                        "view": u,
                        "base_view": v,
                        "rule": p,
                        "base_rule": q,
                        **effect(tag, a, b, j, z, ci),
                    }
                )
    return result


def inputs(root, part, script):
    meta = read(root / "protocol.json")
    files = sealed(root, part)
    if (
        meta["code"] != digest(Path(__file__).with_name(script + ".py"))
        or meta["helpers"] != signature(meta["helpers"])
        or any(digest(root / k) != v for k, v in files.items() if k.endswith(".csv"))
    ):
        raise ValueError("Stale inputs")
    return meta, files


def run(cells, projected, pred, baseline, grade, raw, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    n = 8 if first else 500
    c, cf = inputs(cells, part, "replay_vertex_t2")
    v, vf = inputs(projected, part, "grade_transfer_vertex")
    vm = read(pred / "protocol.json")
    cm = read(baseline / "protocol.json")
    sc = read(grade / "protocol.json")
    rc = read(raw / "protocol.json")
    if (
        vm["small"]
        or v["input"] != digest(pred / "protocol.json")
        or vm["paired"] != cm["paired"]
        or c["score"] != digest(grade / "protocol.json")
        or sc["input"] != digest(baseline / "protocol.json")
        or sc["raw"] != digest(raw / "all/done.json")
        or v["refs"] != rc["refs"]
        or any(
            digest(Path("sewable/eval") / k) != val for k, val in v["checks"].items()
        )
        or len(cf) != n + 2
        or len(vf) != n + 3
    ):
        raise ValueError("Unmatched experiments")
    folder = out / part
    folder.mkdir(exist_ok=True, parents=True)
    record_json(
        folder / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "draw_port_stream",
                    "replay_vertex_t2",
                    "score_joint_runs",
                    "summarize_visual_mates",
                    "solve_shared_lengths",
                )
            ),
            "cells": digest(cells / part / "done.json"),
            "projected": digest(projected / part / "done.json"),
        },
    )
    rows = [
        pack(checked(cells, cf, i), checked(projected, vf, i)) for i in range(1, n + 1)
    ]
    write(folder / "contrasts.csv", summarize(rows))
    record_json(
        folder / "done.json",
        {
            "source": digest(folder / "protocol.json"),
            "table": digest(folder / "contrasts.csv"),
        },
    )
    print("complete", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("cells", "projected", "pred", "baseline", "grade", "raw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
