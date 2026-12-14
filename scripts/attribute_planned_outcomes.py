"""Locate garment-level changes across actions and rules, including partial matches."""

import argparse
from collections import Counter
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from seam_fragments import signature

CORNERS = ("geometry_equal", "geometry_predicted", "program_equal", "program_predicted")
BINARY = ("t2", "verified", "joint", "full_rule")
MATCHES = ("neither", "geometry_only", "program_only", "both")


def trace(r):
    y = r["results"]
    status = (
        "failed"
        if any(not y[m]["valid"] for m in CORNERS)
        else MATCHES[
            sum(
                bit * y[a + "_raw"]["complete"]
                for bit, a in ((1, "geometry"), (2, "program"))
            )
        ]
    )
    if status != "failed":
        for a in ("geometry", "program"):
            if any(
                y[a + "_" + m]["complete"] != y[a + "_raw"]["complete"]
                for m in ("equal", "predicted")
            ):
                raise ValueError("Changed initial match")
    patterns = {}
    for k in BINARY:
        v = [y[m][k] for m in CORNERS]
        if not all(b in (0, 1) for b in v):
            raise ValueError("Nonbinary pass")
        if "same" in r["tags"] and v[:2] != v[2:]:
            raise ValueError("Alias changed outcome")
        patterns[k] = sum(b << i for i, b in enumerate(v))
    return {"stage": status, "patterns": patterns}


def summaries(rows):
    out = []
    for tag in ("all", "unseen", "same", "different", "other"):
        g = [r for r in rows if tag in r["tags"]]
        if not g:
            continue
        for stage in ("total", *MATCHES, "failed"):
            seq = [r for r in g if stage in ("total", r["stage"])]
            if not seq:
                continue
            for k in BINARY:
                freq = Counter(r["patterns"][k] for r in seq)
                bits = {"n" + format(i, "04b")[::-1]: freq[i] for i in range(16)}
                out.append(dict(support=tag, stage=stage, metric=k, n=len(seq), **bits))
    return {"scores.csv": out}


def run(graded, out, first):
    part = "first" if first else "all"
    gm, gf = inputs(graded, part, "evaluate_planned_stitches")
    if gm["small"] or not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Wrong study")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(("draw_port_stream", "evaluate_planned_stitches")),
            "corners": list(CORNERS),
            "graded": digest(graded / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "attribute_planned_outcomes")[1]
    files = {}
    rows = []
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        r = checked(graded, gf, i)
        row = dict(rank=i, source=stamp, input=gf[name], tags=r["tags"], **trace(r))
        if pilot and i <= 120:
            if row != checked(out, pilot, i):
                raise ValueError("Pilot drift")
        else:
            record_json(out / name, row)
        files[name] = digest(out / name)
        rows.append(row)
    finish(out, part, files, summaries(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("graded", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
