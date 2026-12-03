"""Measure how changing the paper moves the inferred interval with the target image fixed."""

import argparse
import csv
import json
from pathlib import Path

from edit_matched_cap_intents import read
from grade_frozen_sleeve_profiles import decode, predictor
from infer_shared_construction_factors import oriented_lengths
from localize_sleeve_damage import digest
from resolve_plain_sleeve_reach import table


def preference(bounds, paper, truth):
    if bounds is None:
        return "no_interval"
    if abs(paper - truth) < 1e-8:
        return "same_targets"
    mid = (paper + truth) / 2
    signed = [(s - mid) * (paper - truth) for s in bounds]
    if min(signed) > 1e-12:
        return "paper"
    if max(signed) < -1e-12:
        return "authored"
    return "overlap"


def run(a):
    proto = read(a.out / "protocol.json")
    qp = a.out / "queries.jsonl"
    if proto["records"] != digest(qp):
        raise ValueError("Changed input")
    queries = {r["id"]: r for r in map(json.loads, qp.read_text().splitlines())}
    pred = predictor(a, proto)
    if list(queries) != list(pred):
        raise ValueError("Incomplete frozen predictions")
    truths = {}
    for b in {r["block"] for r in proto["cases"].values()}:
        truths.update(
            {
                (b, int(r["rank"])): float(r["truth"])
                for r in table(a.reports / f"cap_profile_release_{b}.csv")
                if r["method"] == "both"
                and r["source"] == "geo_surface"
                and int(r["step"]) == 5
            }
        )
    rows = []
    for key, r in proto["cases"].items():
        truth = truths[r["block"], r["rank"]]
        weights = [r["roles"]["received"][h]["torso_mm"] for h in ("f", "b")]
        for view, roles in r["roles"].items():
            qkey = key + "_" + view
            if qkey not in queries:
                continue
            q = queries[qkey]
            if digest(Path(q["images"][0])) != r["photo"]:
                raise ValueError("Different target photograph")
            names, bounds = decode(pred[qkey], roles, weights, 1.2)
            _, uncapped = decode(pred[qkey], roles, weights, float("inf"))
            m = oriented_lengths(json.loads(q["geometry_text"]))
            ratios = []
            for half in ("f", "b"):
                edge = roles[half]
                s, t = m[tuple(edge["sleeve"]), tuple(edge["torso"])]
                if min(s, t) <= 0:
                    raise ValueError("Invalid sleeve measurement")
                ratios.append(s / t)
            paper = min(
                1.2,
                max(
                    1.0,
                    sum(w * v for w, v in zip(weights, ratios, strict=True))
                    / sum(weights),
                ),
            )
            rows.append(
                {
                    "block": r["block"],
                    "rank": r["rank"],
                    "view": view,
                    "front_op": names[0],
                    "back_op": names[1],
                    "truth": truth,
                    "paper": paper,
                    "lo": None if bounds is None else bounds[0],
                    "hi": None if bounds is None else bounds[1],
                    "preference": preference(bounds, paper, truth),
                    "uncapped_lo": None if uncapped is None else uncapped[0],
                    "uncapped_hi": None if uncapped is None else uncapped[1],
                    "uncapped_preference": preference(uncapped, paper, truth),
                }
            )
    if len(rows) != proto["n"]:
        raise ValueError("Incomplete material roles")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "baseline", "reports", "output"):
        p.add_argument(k, type=Path)
    p.set_defaults(prefix_batches=None)
    run(p.parse_args())
