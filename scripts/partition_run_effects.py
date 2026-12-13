"""Exploratory localization of common-start gains by the reference-only ratio certificate."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from project_run_pool import ARMS
from score_live_address import cohorts
from seam_fragments import signature


def summarize(group, m, metric, positive):
    subset = [r for r in group if r["eligible"] == positive]
    counts = {"eligible": len(subset)}
    for label in ("post", "local", "pool"):
        counts[label] = sum(r["outcomes"][m][metric][label] for r in subset)
    for c in ("post", "pool"):
        diffs = [
            r["outcomes"][m][metric]["local"] - r["outcomes"][m][metric][c]
            for r in subset
        ]
        counts["gain_" + c] = diffs.count(1)
        counts["loss_" + c] = diffs.count(-1)
    counts["gain_both"] = sum(
        x["local"] and not x["pool"] and not x["post"]
        for x in (r["outcomes"][m][metric] for r in subset)
    )
    return counts


def run(bounds, fixed, controls, grade, whole, out, first):
    roots = [bounds, fixed, controls, grade, whole]
    names = (
        "audit_run_ratios",
        "check_run_transfer",
        "grade_run_pool",
        "grade_common_start",
        "compare_run_pool",
    )
    meta, h = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    links = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[1]["inputs"][0] != links[0]
        or meta[2]["inputs"][3] != links[1]
        or meta[4]["inputs"][:2] != links[2:4]
        or meta[0]["refs"] != meta[3]["refs"]
    ):
        raise ValueError("Different archives")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature((*names, "project_run_pool", "score_live_address")),
            "inputs": links,
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    metrics = ("verified", "t2", "exact_verified")
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        d, t, c, g, w = [checked(p, hh, i) for p, hh in zip(roots, h, strict=True)]
        hashes = [hh[f] for hh in h]
        eligible = d["values"]["all"]["has_fail_50"]
        if (
            t["input"][0] != hashes[0]
            or c["input"][3] != hashes[1]
            or w["input"][:2] != hashes[2:4]
            or any(c["scores"][m]["eligible"] != eligible for m in ARMS)
        ):
            raise ValueError("Changed eligibility")
        outcomes = {
            m: {
                k: {
                    "post": g["scores"]["post"][k],
                    "local": g["scores"][m][k],
                    "pool": w["scores"][m + "_pool"][k],
                }
                for k in metrics
            }
            for m in ARMS
        }
        row = {
            "rank": i,
            "input": hashes,
            "source": stamp,
            "outcomes": outcomes,
            "eligible": eligible,
            **{k: w[k] for k in ("unseen", "novel", "population")},
        }
        record_json(out / f, row)
        files[f] = digest(out / f)
        rows.append(row)
    table = []
    for tag, group in [("pilot", rows)] if first else cohorts(rows):
        for m in ARMS:
            for metric in metrics:
                for pos in (1, 0):
                    table.append(
                        {
                            "support": tag,
                            "n": len(group),
                            "method": m,
                            "metric": metric,
                            "subset": "conflict" if pos else "rest",
                            **summarize(group, m, metric, pos),
                        }
                    )
    finish(out, "first" if first else "all", files, {"partition.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("bounds", "fixed", "controls", "grade", "whole", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
