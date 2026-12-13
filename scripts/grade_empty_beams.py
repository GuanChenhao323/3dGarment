"""Separate the effect of recovering empty searches from replacing nonempty outputs."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_empty_beams import METHODS
from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RULES, evaluate
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact


def evaluate_entry(entry, ref, target, truth):
    t = entry["actions"]
    b = compare(shape(t) if t else None, target)
    stats, proof = evaluate(
        ref,
        contour_key(*target),
        truth,
        {
            "drawing": entry["drawing"],
            "solutions": dict.fromkeys(RULES, entry["solution"]),
        },
        b["exact"],
    )
    return {**stats["program"], "exact": b["exact"], "oriented": b["oriented"]}, proof


def report(rows):
    table = []
    for key in ("reject", "merged", "vote", *METHODS):
        for name, seq in (
            ("empty", [r for r in rows if r["empty"]]),
            ("nonempty", [r for r in rows if not r["empty"]]),
            ("total", rows),
        ):
            a = [r["scores"][key] for r in seq]
            table.append(
                {
                    "support": "total",
                    "subset": name,
                    "method": key,
                    "n": 500,
                    "eligible": len(seq),
                    **{
                        k: v
                        for k, v in aggregate(a, FIELDS + ("exact", "oriented")).items()
                        if k != "cd_um"
                    },
                    "gain": sum(
                        v["verified"] and not r["scores"]["reject"]["verified"]
                        for v, r in zip(a, seq, strict=True)
                    ),
                    "loss": sum(
                        r["scores"]["reject"]["verified"] and not v["verified"]
                        for v, r in zip(a, seq, strict=True)
                    ),
                }
            )
    return table


def run(paired, refs, draw, old, out):
    dm, df = inputs(draw, "all", "draw_empty_beams")
    _, pilot = inputs(draw, "first", "draw_empty_beams")
    om, of = inputs(old, "all", "grade_fragment_votes")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or om["refs"] != digest(refs)
        or om["paired"] != digest(paired / "paired.json")
        or len(df) != 15
        or len(pilot) != 3
        or any(df[f] != v for f, v in pilot.items())
    ):
        raise ValueError("Source drift")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **dm["helpers"],
                **om["helpers"],
                **signature(
                    (
                        "draw_empty_beams",
                        "grade_fragment_votes",
                        "score_prefix_beam",
                        "grade_port_stream",
                    )
                ),
            },
            "pred": digest(draw / "all/done.json"),
            "base": digest(old / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs), 1):
        f = f"case_{i:03d}.json"
        b = checked(old, of, i)
        base = b["scores"]["native_plain"]
        new = b["scores"]["native_merged"]
        empty = i in dm["ranks"]
        if empty != bool(base["generation_rejected"]):
            raise ValueError("Unexpected rejection")
        scores = {"reject": base, "merged": new, "vote": new if empty else base}
        traces = {}
        if empty:
            d = checked(draw, df, i)
            if d["input"][2] != b["input"][0]:
                raise ValueError("Different path")
            target = structure(json.loads(ref["geometry_text"]))
            truth = reference(ref)
            for k in METHODS:
                owner = d["owners"][k]
                if owner == k:
                    scores[k], traces[k] = evaluate_entry(
                        d["entries"][k], ref, target, truth
                    )
                else:
                    scores[k] = scores[owner]
        else:
            scores.update(dict.fromkeys(METHODS, base))
        row = {
            "rank": i,
            "source": stamp,
            "input": of[f],
            "draw": df.get(f),
            "empty": empty,
            "scores": scores,
        }
        record_json(out / f, json.loads(compact({**row, "proof": traces})))
        rows.append(row)
        files[f] = digest(out / f)
        if i % 100 == 0:
            print(i, flush=True)
    if len(rows) != 500:
        raise ValueError("Missing rank")
    finish(out, "all", files, {"fallback.csv": report(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "old", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
