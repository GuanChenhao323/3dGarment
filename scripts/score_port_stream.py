"""Score free-boundary sewing plans independently of coordinate generation."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from anonymous_pattern import END, NEXT, plan
from audit_sewn_order import LEVELS, levels
from audit_stitch_novelty import index, support
from predict_port_stream import ARMS
from predict_remaining_counts import BLIND, verify
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import structure
from summarize_visual_mates import interval, write
from train_port_stream import factor, helpers

ALL = ("prefix", *ARMS)
PAIRS = (
    ("ports", "refilled"),
    ("ports", "dense"),
    ("ports", "prefix"),
    ("refilled", "dense"),
    ("dense", "prefix"),
)
CHECKS = ("both", "oriented", "collapsed", "exact")


def topology(path):
    if path["status"] != "ok":
        return None
    a = path["actions"]
    if "gaps" in path and factor(a) != (path["events"], path["gaps"]):
        raise ValueError("Gap mismatch")
    names, links, _ = plan(a)
    ends = [-1] + [i for i, t in enumerate(a) if t in (NEXT, END)]
    sizes = {p: ends[i + 1] - ends[i] - 1 for i, p in enumerate(names)}
    return sizes, [(tuple(a), tuple(b), f) for a, b, f in links]


def evaluate(v, target):
    z = levels(v, target)
    z["panels"] = int(v is not None and len(v[0]) == len(target[0]))
    z["stitches"] = int(v is not None and len(v[1]) == len(target[1]))
    return z


def summarize(rows):
    table = []
    tests = []
    parts = list(groups(rows))
    for label in ("new_exact", "new_runs", "new_panels"):
        g = [r for r in rows if r["group"] == label]
        if g:
            parts.append((label, g))
    for tag, g in parts:
        for m in ALL:
            table.append(
                {
                    "support": tag,
                    "n": len(g),
                    "method": m,
                    **{
                        k: sum(r[m][k] for r in g)
                        for k in (*LEVELS, "panels", "stitches")
                    },
                }
            )
        for a, b in PAIRS:
            delta = np.array(
                [[r[a][k] - r[b][k] for k in CHECKS] for r in g], dtype=float
            )
            for key, z, ci in zip(CHECKS, delta.T, interval(delta), strict=True):
                tests.append(effect(tag, a, b, key, z, ci))
    return table, tests


def load(pred, paired, base, blind):
    stamp = digest(paired / "paired.json")
    source = read(pred / "protocol.json")
    seal = read(pred / "done.json")
    prior = read(blind / "protocol.json")
    if (
        source["code"] != digest(Path(__file__).with_name("predict_port_stream.py"))
        or source["helpers"] != helpers()
        or source["paired"] != stamp
        or source["n"] not in (8, 500)
        or seal["source"] != digest(pred / "protocol.json")
        or prior["base"] != digest(base / "sealed.json")
        or read(base / "sealed.json")["paired"] != stamp
        or prior["helpers"] != signature(prior["helpers"])
        or prior["code"]
        != digest(Path(__file__).with_name("predict_remaining_counts.py"))
    ):
        raise ValueError("Stale inputs")
    paths = {}
    n = source["n"]
    for m in ARMS:
        path = pred / (m + ".json")
        if seal["files"][m] != digest(path):
            raise ValueError("Changed predictions")
        paths[m] = read(path)
    original = verify(blind, BLIND)["prefix"]
    if len(original) != 500:
        raise ValueError("Missing baseline")
    paths["prefix"] = original[:n]
    if any([v["rank"] for v in seq] != list(range(1, n + 1)) for seq in paths.values()):
        raise ValueError("Order mismatch")
    return paths, n


def run(paired, refs, base, blind, pred, out):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    paths, n = load(pred, paired, base, blind)
    train = paired / "geometry.train.jsonl"
    if digest(train) != read(paired / "paired.json")["train"]["geometry"]["sha256"]:
        raise ValueError("Bad inventory")
    cases = cohort(paired, refs)[:n]
    lut, ids = index(train)
    if len(ids) != 10000 or len({c["design_id"] for c in cases} - ids) != n:
        raise ValueError("Overlap")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "audit_sewn_order",
                    "audit_stitch_novelty",
                    "stitch_topology",
                    "score_coupled_images",
                    "score_joint_runs",
                    "summarize_visual_mates",
                    "solve_shared_lengths",
                )
            ),
            "input": digest(pred / "done.json"),
            "baseline": digest(blind / "done.json"),
            "reference": digest(refs),
            "n": n,
        },
    )
    rows = []
    for i, c in enumerate(cases):
        target = structure(json.loads(c["geometry_text"]))
        label = support(lut.seen(lut.keys(target)))
        row = {"rank": i + 1, "group": label, "unseen": int(label != "seen")}
        for m in ALL:
            r = paths[m][i]
            if m == "prefix":
                v = structure(r["geometry"]) if r["status"] == "ok" else None
            else:
                v = topology(r)
            row[m] = evaluate(v, target)
        if row["refilled"]["valid"] and (
            factor(paths["dense"][i]["actions"])[0] != paths["refilled"][i]["events"]
            or any(row["dense"][k] != row["refilled"][k] for k in LEVELS[:5])
        ):
            raise ValueError("Refill changed sewing")
        rows.append(row)
    counts = Counter(r["group"] for r in rows)
    if n == 500 and counts != {
        "seen": 389,
        "new_exact": 48,
        "new_runs": 49,
        "new_panels": 14,
    }:
        raise ValueError("Changed split")
    record_json(out / "cases.json", rows)
    files = {"cases.json": digest(out / "cases.json")}
    for name, table in zip(
        ("summary.csv", "contrasts.csv"), summarize(rows), strict=True
    ):
        write(out / name, table)
        files[name] = digest(out / name)
    record_json(
        out / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )
    print("complete", n, dict(counts), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "base", "blind", "pred", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
