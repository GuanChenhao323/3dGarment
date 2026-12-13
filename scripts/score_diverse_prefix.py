"""Check structural diversity and recall at the same number of active branches."""

import argparse
import json
from pathlib import Path

import numpy as np
from beam_prefix import archive, choices
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from diverse_prefix import BATCH, WIDTH, helpers
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_prefix_beam import METRICS, evaluate, summarize
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import structure
from summarize_visual_mates import interval


def compare(rows):
    tab = summarize(rows)["summary.csv"]
    tests = []
    parts = list(groups(rows))
    for label in ("new_exact", "new_runs", "new_panels", "new_order"):
        g = [
            r
            for r in rows
            if (r["novel"] if label == "new_order" else r["group"] == label)
        ]
        if g:
            parts.append((label, g))
    for label, g in parts:
        hits = {
            k: sum(max(r["old"]["any"][k], r["any"][k]) for r in g) for k in METRICS
        }
        for r in tab:
            if r["support"] == label:
                r.update({"pooled_" + k: v for k, v in hits.items()})
        for m in ("sum", "mean", "any"):
            diffs = np.array([[v[m][k] - v["old"][m][k] for k in METRICS] for v in g])
            for k, z, ci in zip(METRICS, diffs.T, interval(diffs), strict=True):
                tests.append(effect(label, m, m, k, z, ci))
    return {"summary.csv": tab, "pairs.csv": tests}


def run(paired, refs, beam, baseline, diverse, out, first):
    part = "first" if first else "all"
    cfg, orig = archive(beam, "all")
    m, old = inputs(baseline, "all", "score_prefix_beam")
    meta = read(diverse / "protocol.json")
    files = sealed(diverse, part)
    n = 8 if first else 500
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["code"] != digest(Path(__file__).with_name("diverse_prefix.py"))
        or meta["helpers"] != helpers()
        or meta["baseline"] != digest(beam / "all/done.json")
        or m["pred"] != digest(beam / "protocol.json")
        or m["refs"] != digest(refs)
        or not meta["paired"] == cfg["paired"] == digest(paired / "paired.json")
        or meta["width"] != WIDTH
    ):
        raise ValueError("Wrong study")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **m["helpers"],
                **signature(
                    (
                        "diverse_prefix",
                        "score_prefix_beam",
                        "compare_vertex_transfer",
                        "draw_port_stream",
                    )
                ),
            },
            "pred": digest(diverse / "protocol.json"),
            "baseline": digest(baseline / "all/done.json"),
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    record_json(
        out / ("input_" + part + ".json"),
        {"source": stamp, "input": digest(diverse / part / "done.json")},
    )
    cases = cohort(paired, refs)
    rows = []
    seals = {}
    for start in range(0, n, BATCH):
        path = diverse / f"batch_{start + 1:03d}.json"
        if digest(path) != files[path.name]:
            raise ValueError("Changed inputs")
        block = read(path)
        if block["start"] != len(rows) or block["source"] != digest(
            diverse / "protocol.json"
        ):
            raise ValueError("Wrong start")
        for paths, picks in zip(block["beam"], block["picks"], strict=True):
            i = len(rows)
            if picks != choices(paths) or len(paths) > WIDTH:
                raise ValueError("Lookahead selection")
            r = checked(baseline, old, i + 1)
            t = structure(json.loads(cases[i]["geometry_text"]))
            new = evaluate({"beam": paths, "one": orig[i]["one"], "picks": picks}, t)
            if new["prefix"] != r["prefix"]:
                raise ValueError("Baseline changed")
            row = {
                "source": stamp,
                "rank": i + 1,
                "unseen": r["unseen"],
                "group": r["group"],
                "novel": r["novel"],
                "old": r,
                **new,
            }
            f = out / f"case_{i + 1:03d}.json"
            record_json(f, row)
            seals[f.name] = digest(f)
            rows.append(row)
    if len(rows) != n:
        raise ValueError("Missing cases")
    finish(out, part, seals, compare(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "beam", "baseline", "diverse", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
