"""Audit retention of feasible ordered recombinations and paired changes to the cyclic graph."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from anonymous_pattern import END, NEXT
from diagnose_slots import truth
from fragment_pool import NORMALIZE, library, witness
from grade_fragments import checked, grade, summarize
from predict_stitch_program import digest, read, record_json
from score_slots import inputs
from seam_fragments import encode, neighbours, signature
from summarize_visual_mates import write


def check_new(old, new):
    meta = read(new / "protocol.json")
    note = read(new / "prediction.json")
    done = read(new / "done.json")
    parent = read(old / "protocol.json")
    if (
        meta["code"] != digest(Path(__file__).with_name("predict_screened.py"))
        or any(
            parent[k] != meta[k]
            for k in ("data", "plan", "ranking", "similarity", "fit")
        )
        or any(
            digest(Path(__file__).with_name(k + ".py")) != v
            for k, v in meta["helpers"].items()
        )
        or note["original"] != digest(old / "done.json")
        or note["source"] != digest(new / "protocol.json")
        or done["source"] != digest(new / "prediction.json")
        or set(done["files"]) != set(read(old / "done.json")["files"])
        or any(digest(new / k) != v for k, v in done["files"].items())
    ):
        raise ValueError("Unsealed update")
    return meta


def reachable(target, rows, order):
    prefix, suffix = set(), set()
    ids = set()
    seen = False
    for k in order[:256]:
        r = rows[k]
        if r.key in ids:
            continue
        ids.add(r.key)
        seen |= target == r.key
        for x, _, h in r.left:
            if target.startswith(r.key[:x]):
                prefix.add((x, h, k))
            if target.endswith(r.key[x:]):
                suffix.add((len(target) - len(r.key) + x, h, k))
    same = any((x, h, k) in suffix for x, h, k in prefix)
    cross = any(
        x == y and h == l and k != j for x, h, k in prefix for y, l, j in suffix
    )
    return seen or same or cross, seen or cross


def annotate(target, rows, order, old, new, ref):
    if old["whole"] != new["whole"]:
        raise ValueError("Changed control")
    record = {}
    allowed, distinct = reachable(target, rows, order)
    if allowed != (ref["ports_aligned"]["splice"] <= min(256, len(rows))):
        raise ValueError("Different retrieval support")
    record.update(supported=int(allowed), distinct=int(distinct))
    for name, obj in (("rank", old), ("screen", new)):
        keys = []
        for j in obj["mixed"]["ids"]:
            t = witness(rows, order, obj["sources"][j])
            if list(t) != obj["paths"][j]:
                raise ValueError("Invalid witness")
            keys.append(t.translate(NORMALIZE))
        if target in keys and not distinct:
            raise ValueError("Unsupported proposal")
        record[name + "_retained"] = int(target in keys)
    return record


def paired(rows):
    table = []
    for support in ("total", "seen", "unseen"):
        part = [
            r
            for r in rows
            if support == "total" or r["unseen"] == int(support == "unseen")
        ]
        if not part:
            continue
        t = {k: sum(r["audit"][k] for r in part) for k in part[0]["audit"]}
        for k in ("exact", "any_graph", "any_ordered"):
            d = [r["mixed"][k] - r["original"][k] for r in part]
            t[k + "_gain"] = d.count(1)
            t[k + "_loss"] = d.count(-1)
        t["cuts"] = sum(r["examined"] for r in part)
        t["median_us"], t["p95_us"] = np.rint(
            np.percentile([r["microseconds"] for r in part], [50, 95])
        ).astype(int)
        table.append(dict(support=support, n=len(part), **t))
    return table


def run(
    features, data, fit, plan, paired_dir, refs, baseline, old, new, support, out, first
):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    checked(baseline, old)
    meta = check_new(old, new)
    order, _ = neighbours(features, data, fit, plan)
    if (
        hashlib.sha256(order.tobytes()).hexdigest() != meta["ranking"]
        or digest(data / "protocol.json") != meta["data"]
        or read(support / "protocol.json")["ranking"] != meta["ranking"]
    ):
        raise ValueError("Wrong sources")
    rows, _ = library(data)
    cases, keys, unseen = inputs(paired_dir, refs, baseline)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "pred": digest(new / "done.json"),
            "support": digest(support / "grading.json"),
            "refs": digest(refs),
            "baseline": digest(baseline / "done.json"),
            "helpers": signature(
                (
                    "score_slots",
                    "stitch_topology",
                    "grade_fragments",
                    "diagnose_slots",
                    "fragment_pool",
                )
            ),
        },
    )
    results = []
    for i, c in enumerate(cases[:8] if first else cases, 1):
        name = f"case_{i:03d}.json"
        a, b = read(old / name), read(new / name)
        g = json.loads(c["geometry_text"])
        r = grade(b, g, keys, i)
        r["original"] = grade(a, g, keys, i)["mixed"]
        panels = encode(*truth(g))
        target = bytes([NEXT]).join(p[1:] for p in panels) + bytes([END])
        r["audit"] = annotate(target, rows, order[i - 1], a, b, read(support / name))
        if r["unseen"] != unseen[i - 1]:
            raise ValueError("Wrong support")
        r.update(
            examined=b["audit"]["examined"], microseconds=b["audit"]["microseconds"]
        )
        record_json(out / name, r)
        results.append(r)
        if i % 100 == 0:
            print(i, flush=True)
    d = out / ("first" if first else "all")
    d.mkdir()
    write(d / "summary.csv", summarize(results))
    write(d / "paired.csv", paired(results))
    print("complete", len(results), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "fit",
        "plan",
        "paired_dir",
        "refs",
        "baseline",
        "old",
        "new",
        "support",
        "out",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
