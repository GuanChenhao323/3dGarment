"""Evaluate count prediction and the resulting complete drawings separately."""

import argparse
import json
from pathlib import Path

import numpy as np
from predict_remaining_counts import BLIND, ORACLE, targets, verify
from predict_stitch_program import digest, read, record_json
from score_anonymous import inventory
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import reference
from score_visual_query import FULL, fidelity, metrics
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import compact

ARMS = ("plain", *BLIND, ORACLE)
PAIRS = (
    ("forecast", "plain"),
    ("forecast", "prefix"),
    ("forecast", "shifted"),
    ("prefix", "plain"),
    (ORACLE, "prefix"),
    (ORACLE, "forecast"),
)
KEYS = (
    "panel_count",
    "seam_count",
    "both",
    "exact",
    "collapsed",
    "complete",
    "iou_ppm",
    "f1_ppm",
)


def hits(counts, target):
    p, s = [int(a == b) for a, b in zip(counts, target, strict=True)]
    return {"plan_panels": p, "plan_seams": s, "plan_both": p * s}


def measure(d, truth, keys, gt, decl, cache):
    z = metrics(d, truth, keys)
    z["both"] = z["panel_count"] * z["seam_count"]
    z["collapsed"] = 0
    if z["valid"]:
        sizes, seams = structure(d["geometry"])
        z["collapsed"] = int(
            contour_key(sizes, seams, True) == contour_key(*truth, True)
        )
    token = compact(d)
    if token not in cache:
        cache[token] = fidelity(d, gt, decl)
    z.update(cache[token])
    if (
        z["complete"] > z["seam_count"]
        or z["exact"] > z["collapsed"]
        or z["collapsed"] > z["both"]
    ):
        raise ValueError("Inconsistent alignment")
    return z


def summarize(rows):
    summary = []
    contrasts = []
    for tag, g in groups(rows):
        for m in ARMS:
            stats = {k: sum(r[m][k] for r in g) for k in g[0][m]}
            for k in FULL[1:]:
                stats[k] = round(stats[k] / len(g))
            if sum(stats[k] for k in ("valid", "generation_rejected", "limit")) != len(
                g
            ):
                raise ValueError("Dropped design")
            summary.append(
                {
                    "support": tag,
                    "n": len(g),
                    "method": m,
                    "guided": int(m in ("forecast", "shifted", ORACLE)),
                    **stats,
                }
            )
        for a, b in PAIRS:
            delta = np.array(
                [
                    [
                        (r[a][k] - r[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in KEYS
                    ]
                    for r in g
                ]
            )
            contrasts.extend(
                effect(tag, a, b, key, z, ci)
                for key, z, ci in zip(KEYS, delta.T, interval(delta), strict=True)
            )
    return summary, contrasts


def run(paired, refs, pred, baseline, decode, out, small):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    blind = decode / "blind"
    diag = decode / "diagnostic"
    protocol = read(blind / "protocol.json")
    saved = read(pred / "sealed.json")
    if (
        protocol["code"]
        != digest(Path(__file__).with_name("predict_remaining_counts.py"))
        or protocol["helpers"] != signature(protocol["helpers"])
        or protocol["base"] != digest(pred / "sealed.json")
        or saved["paired"] != digest(paired / "paired.json")
        or saved["files"]["draw.json"] != digest(pred / "draw.json")
        or read(baseline / "protocol.json")["source"] != digest(pred / "done.json")
        or read(diag / "protocol.json")
        != {**protocol, "blind": digest(blind / "done.json"), "reference": digest(refs)}
    ):
        raise ValueError("Changed decoding or control")
    n = 8 if small else 500
    draws = {
        "plain": read(pred / "draw.json")[:n],
        **verify(blind, BLIND),
        **verify(diag, (ORACLE,)),
    }
    plans = {
        m: read((diag if m == ORACLE else blind) / m / "counts.json")
        for m in ("forecast", "shifted", ORACLE)
    }
    if (
        any(len(d) != n for d in [*draws.values(), *plans.values()])
        or plans["shifted"] != plans["forecast"][-1:] + plans["forecast"][:-1]
        or read(blind / "prefix/counts.json") is not None
    ):
        raise ValueError("Changed cohort or control")
    cases = cohort(paired, refs)[:n]
    train, keys = inventory(paired, False)
    if len({c["design_id"] for c in cases} - train) != n or plans[ORACLE] != [
        targets(c) for c in cases
    ]:
        raise ValueError("Wrong targets")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "n": n,
            "helpers": signature(
                (
                    "score_visual_query",
                    "score_anonymous",
                    "score_joint_runs",
                    "score_stitch_program",
                    "summarize_visual_mates",
                    "solve_shared_lengths",
                )
            ),
            "baseline": digest(baseline / "protocol.json"),
            "diagnostic": digest(diag / "done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, c in enumerate(cases, 1):
        name = f"case_{i:03d}.json"
        path = out / name
        base = read(baseline / name)
        truth = structure(json.loads(c["geometry_text"]))
        unseen = int(contour_key(*truth) not in keys)
        if not path.exists():
            gt, decl = reference(c)
            v = {"rank": i, "source": stamp, "unseen": unseen}
            cache = {}
            for m in ARMS:
                d = draws[m][i - 1]
                if d["rank"] != i:
                    raise ValueError("Unpaired drawing")
                z = measure(d, truth, keys, gt, decl, cache)
                z.update(
                    hits(
                        plans[m][i - 1] if m in plans else [-1, -1],
                        plans[ORACLE][i - 1],
                    )
                )
                v[m] = z
            record_json(path, v)
        row = read(path)
        if (
            row["source"] != stamp
            or row["rank"] != i
            or row["unseen"] != unseen
            or base["rank"] != i
            or any(
                row["plain"][k] != base["plain"]["raw"][k]
                for k in ("valid", "exact", "novel", *FULL)
            )
        ):
            raise ValueError("Baseline or cohort changed")
        rows.append(row)
        files[name] = digest(path)
        if i % 50 == 0:
            print(i, flush=True)
    table, contrasts = summarize(rows)
    for k, data in (("summary.csv", table), ("contrasts.csv", contrasts)):
        write(out / k, data)
        files[k] = digest(out / k)
    record_json(out / "done.json", {"source": stamp, "files": files})
    print("complete", len(rows), len(table), len(contrasts), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "pred", "baseline", "decode", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
