"""Evaluate archived local mixtures with matched greedy and shifted controls."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import METRICS, compare_path
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

from sewable.gen.stitch_program import ARMS
from sewable.gen.train import target_of

MODES = ("greedy", "aligned", "shifted")


def compare(rows):
    totals = []
    contrasts = []
    for group in ("total", "seen", "unseen"):
        part = [
            r for r in rows if group == "total" or r["unseen"] == int(group == "unseen")
        ]
        if not part:
            continue
        for a in ARMS:
            meta = {"support": group, "arm": a, "n": len(part)}
            scores = {}
            for m in MODES:
                cases = [r[a][m] for r in part]
                scores[m] = np.array([[s[k] for k in METRICS] for s in cases])
                totals.append(
                    {
                        **meta,
                        "mode": m,
                        **{
                            k: sum(s[k] for s in cases)
                            for k in (*METRICS, "changed", "eligible")
                        },
                    }
                )
            for m in ("greedy", "shifted"):
                diff = scores["aligned"] - scores[m]
                for k, v, (avg, lo, hi) in zip(
                    METRICS, diff.T, interval(diff), strict=True
                ):
                    contrasts.append(
                        {
                            **meta,
                            "control": m,
                            "metric": k,
                            "higher": int((v > 0).sum()),
                            "lower": int((v < 0).sum()),
                            "tied": int((v == 0).sum()),
                            "ppm": avg,
                            "lo_ppm": lo,
                            "hi_ppm": hi,
                        }
                    )
    return totals, contrasts


def run(paired, pred, vote, out):
    cfg = read(vote / "protocol.json")
    src = read(pred / "protocol.json")
    ref = read(paired / "paired.json")
    if (
        cfg["source"] != digest(pred / "protocol.json")
        or cfg["code"] != digest(Path(__file__).with_name("panel_vote.py"))
        or src["pilot"]
        or src["paired"] != digest(paired / "paired.json")
        or any(
            digest(paired / f"geometry.{s}.jsonl") != ref[s]["geometry"]["sha256"]
            for s in ("train", "val")
        )
        or any(
            digest(p / k) != v
            for p, o in ((pred, src), (vote, cfg))
            for k, v in o["files"].items()
        )
    ):
        raise ValueError("Study changed")
    ids = set()
    keys = set()
    for r in records(paired / "geometry.train.jsonl"):
        if r["split"] != "train" or r["design_id"] in ids:
            raise ValueError("Train overlap")
        ids.add(r["design_id"])
        keys.add(contour_key(*structure(json.loads(target_of(r)))))
    cases = list(records(paired / "geometry.val.jsonl"))
    if (
        len(ids) != 10000
        or len(cases) != 500
        or len({r["design_id"] for r in cases} - ids) != 500
        or any(r["split"] != "val" for r in cases)
    ):
        raise ValueError("Validation split")
    n = 8 if cfg["pilot"] else 500
    targets = [structure(json.loads(target_of(r))) for r in cases[:n]]
    rows = [
        {"rank": i + 1, "unseen": int(contour_key(*t) not in keys)}
        for i, t in enumerate(targets)
    ]
    if n == 500 and sum(r["unseen"] for r in rows) != 111:
        raise ValueError("Support")
    for a in ARMS:
        for m in MODES:
            greedy = m == "greedy"
            draw = (
                read(pred / a / "legal/draw.json")[:n]
                if greedy
                else read(vote / f"{a}_{m}_draw.json")
            )
            actions = (
                [{"changed": 0, "eligible": 0}] * n
                if greedy
                else read(vote / f"{a}_{m}_actions.json")
            )
            for row, g, act, t in zip(rows, draw, actions, targets, strict=True):
                if g["rank"] != row["rank"] or g["status"] not in (
                    "ok",
                    "generation_rejected",
                    "limit",
                ):
                    raise ValueError("Changed proposal")
                s = (
                    compare_path(structure(g["geometry"]), t)
                    if g["status"] == "ok"
                    else dict.fromkeys(METRICS, 0)
                )
                row.setdefault(a, {})[m] = {
                    **s,
                    "changed": int(act["changed"] > 0),
                    "eligible": int(act["eligible"] > 0),
                }
    totals, contrasts = compare(rows)
    out.mkdir(parents=True, exist_ok=False)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "input": digest(vote / "protocol.json"),
            "helpers": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "score_anonymous_beam",
                    "stitch_topology",
                    "summarize_visual_mates",
                )
            },
        },
    )
    record_json(out / "details.json", rows)
    write(out / "summary.csv", totals)
    write(out / "contrasts.csv", contrasts)
    print("complete", len(totals), len(contrasts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "pred", "vote", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
