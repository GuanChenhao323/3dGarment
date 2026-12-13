"""Permute image-derived predictions only among designs with identical topology and all roles."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from anonymous_pattern import GATHER_MIN, supervision
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from probe_mate_length import curve
from probe_receiver_context import inspect
from seam_fragments import signature

from sewable.gen.train import target_of

HEADS = ("independent", "shared", "program")
REPS = 10000


def block(obj, row):
    g, t, _, _, _, order, codes = supervision(obj)
    if inspect(g, order, codes, row["pred"]) != row["pairs"]:
        raise ValueError("Prediction replay mismatch")
    pred = row["pred"]["aligned"]
    panels = {p["name"]: p for p in g["panels"]}
    roles = tuple(tuple(codes[j][:2]) if codes[j] else () for j in order)
    facts = []
    for i, (j, (a, b, _)) in enumerate(zip(order, g["stitches"], strict=True)):
        c = codes[j]
        if not c or c[0] != "gather":
            continue
        side = c[1]
        d, length = [
            float(curve(panels[k], idx).length())
            for k, idx in ((a, b) if not side else (b, a))
        ]
        facts.append(
            [
                d,
                length,
                1 / c[2],
                *[1 / max(1 + GATHER_MIN, math.exp(pred[m][i][side])) for m in HEADS],
            ]
        )
    return (bytes(t), roles), facts


def matrix(values, clean):
    # designs x gathers x fields. Each matrix entry swaps all predictions of one design.
    d = values[:, :, 0]
    r = values[:, :, 2]
    valid = np.ones_like(d, dtype=bool)
    if clean:
        valid = np.abs(d * r - values[:, :, 1]) <= 3
        valid &= valid.sum(0)[None] >= 2
    err = d[:, None, :, None] * np.abs(r[:, None, :, None] - values[None, :, :, 3:])
    mask = valid[:, None, :, None]
    return int(valid.sum()), np.stack(
        (((err <= 3) & mask).sum(2), (err * mask).sum(2)), -1
    )


def experiment(groups, clean):
    rng = np.random.default_rng(1212)
    draws = np.zeros((REPS, len(HEADS), 2))
    aligned = np.zeros_like(draws[0])
    expected = np.zeros_like(aligned)
    count = blocks = designs = 0
    for items in groups:
        n = len(items)
        if n < 2:
            continue
        total, m = matrix(np.asarray(items), clean)
        if not total:
            continue
        count += total
        blocks += 1
        designs += n
        i = np.arange(n)
        aligned += m[i, i].sum(0)
        expected += m.sum((0, 1)) / n
        # A common within-block permutation for all openings and heads.
        perms = rng.random((REPS, n)).argsort(1)
        draws += m[i, perms].sum(1)
    if not count:
        raise ValueError("No repeated programs")
    rows = []
    for j, k in enumerate(HEADS):
        hits, err = aligned[j]
        null_h, null_e = expected[j]
        p = (
            1
            + (
                np.abs(draws[:, j] - expected[j])
                >= np.abs(aligned[j] - expected[j]) - 1e-9
            ).sum(0)
        ) / (REPS + 1)
        rows.append(
            {
                "support": "val",
                "method": k,
                "n": 500,
                "clean": int(clean),
                "blocks": blocks,
                "designs": designs,
                "seams": count,
                "hits": round(hits),
                "null_hits_milli": round(1000 * null_h),
                "p_hit_ppm": round(1e6 * p[0]),
                "error_um": round(1000 * err / count),
                "null_error_um": round(1000 * null_e / count),
                "p_error_ppm": round(1e6 * p[1]),
            }
        )
    return rows


def run(paired, probe, bound, out):
    meta, files = inputs(probe, "all", "probe_receiver_context")
    f = paired / "program.val.jsonl"
    bm = read(bound / "protocol.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or bm["small"]
        or not meta["paired"] == bm["paired"] == digest(paired / "paired.json")
        or digest(f) != read(paired / "paired.json")["val"]["program"]["sha256"]
        or bm["code"] != digest(Path(__file__).with_name("bound_topology_ratio.py"))
    ):
        raise ValueError("Unpaired inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                ("probe_receiver_context", "anonymous_pattern", "probe_mate_length")
            ),
            "probe": digest(probe / "all/done.json"),
            "bound": digest(bound / "all/done.json"),
            "paired": meta["paired"],
        },
    )
    groups = defaultdict(list)
    cases = list(records(f))
    if len(cases) != 500:
        raise ValueError("Incomplete input")
    for i, v in enumerate(cases, 1):
        key, facts = block(json.loads(target_of(v)), checked(probe, files, i))
        if facts:
            groups[key].append(facts)
    summary = []
    for clean, expected in ((False, 228), (True, 220)):
        rows = experiment(groups.values(), clean)
        if any(v["seams"] != expected for v in rows):
            raise ValueError("Mismatch with interval counts")
        summary.extend(rows)
    finish(out, "all", {}, {"summary.csv": summary})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "probe", "bound", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
