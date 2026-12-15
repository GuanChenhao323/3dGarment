"""Compare readers at identical generated addresses and decompose declaration failures."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from exchange_generated_instructions import join
from predict_stitch_program import digest, read
from score_joint_runs import effect
from summarize_visual_mates import interval

METRICS = ("t2", "strict", "verified", "joint", "correct", "iou_ppm", "f1_ppm")


def check_pair(a, b):
    for key in (
        "complete",
        "matched",
        "n_gt",
        "n_pred",
        "t2",
        "strict",
        "verified",
        "correct",
        "iou_ppm",
        "f1_ppm",
    ):
        if a[key] != b[key]:
            raise ValueError(f"Different scores at shared endpoint: {key}")


def cases(validation, continuation, lookup, exchange):
    meta, files = join(continuation)
    lm, lf = inputs(lookup, "all", "grade_stitch_addresses")
    em, ef = inputs(exchange, "all", "exchange_generated_instructions")
    root = validation / "grade"
    if not (
        meta["scores"] == digest(root / "scores.csv")
        and meta["base"] == digest(root / "protocol.json")
        and em["continuation"] == digest(continuation / "all.json")
        and em["refs"] == lm["refs"] == read(root / "protocol.json")["reference"]
    ):
        raise ValueError("Mixed cohorts")
    stamp = digest(continuation / "protocol.json")
    for i in range(1, 501):
        k = f"case_{i:03d}.json"
        item = read(continuation / k)
        e = checked(exchange, ef, i)
        if not (
            files[k] == digest(continuation / k) == e["input"]
            and item["protocol"] == stamp
            and item["rank"] == i
        ):
            raise ValueError("Corrupt continuation")
        a = item["arms"]
        b = checked(lookup, lf, i)["results"]
        for arm in ("program", "geometry"):
            check_pair(a[arm]["scores"]["equal"], b[arm + "_equal"])
        check_pair(a["program"]["scores"]["predicted"], b["program_emitted"])
        r = dict(a["continued"]["scores"]["predicted"])
        if bool(e["continued"]) != bool(r["complete"]) or bool(r["complete"]) != bool(
            b["geometry_procedure"]["complete"]
        ):
            raise ValueError("Inconsistent complete coverage")
        r["joint"] = (
            e["continued"]["scores"]["predicted"]["joint"] if e["continued"] else 0
        )
        yield r, b["geometry_procedure"], e


def contrasts(data):
    z = np.array(
        [
            [(a[k] - b[k]) / (1e6 if k.endswith("_ppm") else 1) for k in METRICS]
            for a, b, _ in data
        ]
    )
    return [
        effect("all", "continued_predicted", "geometry_procedure", k, col, ci)
        for k, col, ci in zip(METRICS, z.T, interval(z), strict=True)
    ]


def reason(v):
    if v["failed"]:
        return "solver"
    if not v["directed"]:
        return "residual"
    if not v["t2"]:
        return "t2_fail"
    if v["t1_fail"]:
        return "cut"
    if not v["stable"]:
        return "rematch"
    return "pass"


def breakdown(data):
    for arm in ("program", "continued"):
        for tag in ("all", "ordinary", "other"):
            g = [
                e[arm]["scores"]
                for _, _, e in data
                if e[arm] and tag in ("all", e["group"])
            ]
            flags = [reason(r["declared"]) for r in g]
            if flags.count("pass") != sum(r["declared"]["verified"] for r in g):
                raise ValueError("Verification mismatch")
            yield dict(
                arm=arm,
                support=tag,
                complete=len(g),
                **{
                    k: flags.count(k)
                    for k in ("solver", "residual", "t2_fail", "cut", "rematch", "pass")
                },
                role_only=sum(
                    not r["predicted"]["verified"]
                    and r["mismatched"]["verified"]
                    and not r["values"]["verified"]
                    for r in g
                ),
                value_only=sum(
                    not r["predicted"]["verified"]
                    and not r["mismatched"]["verified"]
                    and r["values"]["verified"]
                    for r in g
                ),
                either=sum(
                    not r["predicted"]["verified"]
                    and r["mismatched"]["verified"]
                    and r["values"]["verified"]
                    for r in g
                ),
                requires_both=sum(
                    r["declared"]["verified"]
                    and not any(
                        r[k]["verified"] for k in ("predicted", "mismatched", "values")
                    )
                    for r in g
                ),
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "continuation", "lookup", "exchange"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--failures", action="store_true")
    args = vars(ap.parse_args())
    failures = args.pop("failures")
    data = list(cases(**args))
    rows = list(breakdown(data)) if failures else contrasts(data)
    w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
