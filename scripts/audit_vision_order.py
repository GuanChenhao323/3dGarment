"""Measure nearest-training support for ordered seams before any gap reconstruction."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_sewn_order import sewn
from audit_stitch_novelty import records
from predict_stitch_program import digest, read, record_json
from score_joint_runs import effect
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval, write

from sewable.gen.train import target_of

FIELDS = ("both", "oriented", "collapsed", "exact")
NAMES = ("cells", "spatial", "projected", "shift_projected")


def keys(t):
    sizes, links = t
    return (
        (len(sizes), len(links)),
        sewn(t, True),
        contour_key(*t, True),
        contour_key(*t),
    )


def hits(source, q, ranks):
    if (
        len(ranks) != 8
        or len(set(ranks)) != 8
        or min(ranks) < 0
        or max(ranks) >= len(source)
    ):
        raise ValueError("Invalid neighbors")
    result = []
    for top in (1, 8):
        z = [
            int(any(source[j][k] == q[k] for j in ranks[:top]))
            for k in range(len(FIELDS))
        ]
        if sorted(z, reverse=True) != z:
            raise ValueError("Non-nested hits")
        result.extend(z)
    return result


def read_keys(paired, split, n):
    path = paired / f"geometry.{split}.jsonl"
    if digest(path) != read(paired / "paired.json")[split]["geometry"]["sha256"]:
        raise ValueError("Changed paired source")
    values = []
    for r in records(path):
        if r["split"] != split or r["task"] != "img2pat":
            raise ValueError("Invalid split")
        values.append(keys(structure(json.loads(target_of(r)))))
        if len(values) == n:
            break
    if len(values) != n:
        raise ValueError("Lost rows")
    return values


def summarize(train, queries, rankings):
    data = {}
    for name in NAMES:
        data[name] = np.asarray(
            [
                hits(train, q, idx)
                for q, idx in zip(queries, rankings[name], strict=True)
            ]
        )
    inventory = [{r[j] for r in train} for j in range(len(FIELDS))]
    avail = np.array(
        [[int(v in lut) for v, lut in zip(q, inventory, strict=True)] for q in queries]
    )
    if any(np.any(x[:, 4:] > avail) for x in data.values()):
        raise ValueError("Outside bank")
    unseen = avail[:, -1] == 0
    if len(queries) == 500 and unseen.sum() != 111:
        raise ValueError("Wrong support")
    labels = FIELDS + tuple(k + "8" for k in FIELDS)
    rows = []
    comparisons = []
    for tag, mask in (
        ("total", np.ones(len(queries), bool)),
        ("seen", ~unseen),
        ("unseen", unseen),
    ):
        if not mask.any():
            continue
        for name, x in data.items():
            rows.append(
                {
                    "support": tag,
                    "n": int(mask.sum()),
                    "method": name,
                    **{
                        "available_" + k: int(z)
                        for k, z in zip(FIELDS, avail[mask].sum(0), strict=True)
                    },
                    **dict(zip(labels, x[mask].sum(0).tolist(), strict=True)),
                }
            )
        for control in ("cells", "spatial", "shift_projected"):
            delta = data["projected"][mask] - data[control][mask]
            for field, z, ci in zip(labels, delta.T, interval(delta), strict=True):
                comparisons.append(effect(tag, "projected", control, field, z, ci))
    return rows, comparisons


def run(paired, probe, features, check, out, pilot):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    n, m = (128, 128) if pilot else (10000, 500)
    bank = read(probe / "rankings.json")
    proj = read(check / "rankings.json")
    decision = read(check / "decision.json")
    feat = read(features / "protocol.json")
    if (
        bank["train"] != n
        or bank["val"] != m
        or bank["helpers"] != signature(bank["helpers"])
        or bank["code"] != digest(Path(__file__).with_name("probe_frozen_vision.py"))
        or proj["code"] != digest(Path(__file__).with_name("check_projected_vision.py"))
        or proj["control"] != digest(probe / "rankings.json")
        or decision["source"] != digest(check / "rankings.json")
        or proj["source"] != digest(features / "done.json")
        or feat["paired"] != digest(paired / "paired.json")
        or feat["source"] != bank["source"]
        or feat["pilot"] != pilot
    ):
        raise ValueError("Wrong study")
    ids = proj["ids"]
    ranks = {
        "cells": bank["ids"]["cells"],
        "spatial": bank["ids"]["spatial"],
        "projected": ids,
        "shift_projected": ids[-1:] + ids[:-1],
    }
    table, tests = summarize(
        read_keys(paired, "train", n), read_keys(paired, "val", m), ranks
    )
    if {r["method"]: r["exact"] for r in table if r["support"] == "total"} != decision[
        "counts"
    ]:
        raise ValueError("Changed original retrieval")
    out.mkdir(exist_ok=True, parents=True)
    files = {}
    for name, rows in (("summary.csv", table), ("contrasts.csv", tests)):
        write(out / name, rows)
        files[name] = digest(out / name)
    record_json(
        out / "done.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(check / "decision.json"),
            "helpers": signature(
                (
                    "audit_sewn_order",
                    "stitch_topology",
                    "summarize_visual_mates",
                    "score_joint_runs",
                )
            ),
            "files": files,
        },
    )
    print("complete", m, len(table), len(tests), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "probe", "features", "check", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--pilot", action="store_true")
    run(**vars(ap.parse_args()))
