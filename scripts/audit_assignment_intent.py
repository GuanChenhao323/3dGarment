"""Quantify program ambiguity at fixed edge classes or full serialized topology."""

import argparse
import json
import math
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import median

import numpy as np
from anonymous_pattern import CLOSE, OPEN, supervision
from audit_prefix_addresses import analyze
from audit_stitch_novelty import records
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_vertex import sealed
from predict_stitch_program import digest, read, record_json
from prepare_anonymous import declaration
from probe_mate_length import curve
from seam_fragments import signature
from solve_shared_lengths import groups
from stitch_topology import structure
from train_joint_assignment import labels, strip

from sewable.gen.train import target_of

KEYS = ("classes", "full")


def normalized(t, kind):
    if not OPEN <= t < CLOSE or kind not in range(5):
        raise ValueError("Invalid rule")
    if kind == 0:
        return 0
    return 1 + ((kind - 1) ^ ((t - OPEN) // 2))


def vote(values):
    counts = Counter(values)
    return min(counts, key=lambda v: (-counts[v], v))


def summarize_bucket(group):
    plans = [a for a, _ in group]
    slots = list(zip(*(b for _, b in group), strict=True))
    summary = []
    wiring = set()
    for t in set(plans):
        wiring.add(bytes(OPEN + (v - OPEN) % 2 if OPEN <= v < CLOSE else v for v in t))
    for values in slots:
        roles = [v[0] for v in values]
        common = vote(roles)
        amounts = [v for k, v in values if k == common]
        varies = any(
            len({round(math.exp(v), 5) for k, v in values if k == r}) > 1
            for r in (3, 4)
        )
        summary.append((common, median(amounts), len(set(roles)) > 1, varies))
    return vote(plans), summary, len(wiring) > 1


def inventory(data, paired, small):
    meta = read(data / "protocol.json")
    if (
        meta["paired"] != digest(paired / "paired.json")
        or meta["pilot"]
        or any(
            meta["files"][k] != digest(data / k) for k in ("shapes.npz", "program.npy")
        )
    ):
        raise ValueError("Different training data")
    y = np.load(data / "program.npy", allow_pickle=False)
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        seq = f["steps"][:, 0]
        offsets = f["offsets"]
    if len(offsets) != 10001 or offsets[-1] != len(seq) or len(y) != len(seq):
        raise ValueError("Unpaired labels")
    if small:
        offsets = offsets[:129]
    pools = {k: defaultdict(list) for k in KEYS}
    for i, j in pairwise(offsets):
        t = seq[i:j].tolist()
        v = [
            (normalized(a, int(k)), float(b))
            for a, (k, b) in zip(t, y[i:j], strict=True)
            if OPEN <= a < CLOSE
        ]
        for key, address in (("classes", bytes(strip(t))), ("full", bytes(t))):
            pools[key][address].append((bytes(t), v))
    info = []
    tables = {}
    for k, pool in pools.items():
        rows = {a: summarize_bucket(g) for a, g in pool.items()}
        tables[k] = rows
        stats = Counter()
        for a, (_, slots, conflict) in rows.items():
            n = len(pool[a])
            diff = any(v[2] for v in slots)
            amount = any(v[3] for v in slots)
            stats.update(
                {
                    "buckets": 1,
                    "repeated": int(n > 1),
                    "n": n,
                    "members": n * int(n > 1),
                    "wiring": int(conflict),
                    "wiring_n": n * int(conflict),
                    "roles": int(diff),
                    "roles_n": n * int(diff),
                    "vary": int(amount),
                    "vary_n": n * int(amount),
                    "seams": n * len(slots),
                }
            )
        info.append({"method": k, **stats})
    return tables, info


def ground(obj):
    g, t, _, _, _, order, codes = supervision(obj)
    panels = {p["name"]: p for p in g["panels"]}
    targets = {}
    for j, (left, right, _) in zip(order, g["stitches"], strict=True):
        kind, value, _ = declaration(codes[j])
        role = normalized(t[j], kind)
        length = None
        if role >= 3:
            name, idx = (left, right)[codes[j][1]]
            length = float(curve(panels[name], idx).length())
        targets[j] = (role, value, length)
    return t, [targets[j] for j in sorted(targets)]


def grade(t, target, truth, entry):
    if entry is None:
        pred = None
        slots = [(-1, 0, False, False)] * len(truth)
        pair = [False] * len(truth)
    else:
        saved, slots, _ = entry
        pred = list(saved)
        if strip(t) != strip(pred):
            raise ValueError("Position mismatch")
        a, b = labels(t), labels(pred)
        pair = ((a[:, 0] == b[:, 0]) & (a[:, 2] % 2 == b[:, 2] % 2)).tolist()
    stats = analyze(pred, t, target)
    counts = Counter(
        {
            "supported": int(pred is not None),
            "oriented": stats["oriented"],
            "exact": stats["exact"],
            "seams": len(truth),
            "matched": len(truth) * int(pred is not None),
            "pair_flip": sum(pair),
        }
    )
    for (r, z, d), (p, q, _, _), good in zip(truth, slots, pair, strict=True):
        counts["role"] += int(r == p)
        counts["paired_role"] += int(r == p and good)
        if r < 3:
            continue
        prefix = "modal" if round(math.exp(z), 5) == 1.1 else "other"
        hit = r == p and abs(d * (math.exp(-z) - math.exp(-q))) <= 3
        counts[prefix] += 1
        counts[prefix + "_support"] += int(pred is not None)
        counts[prefix + "_role"] += int(r == p)
        counts[prefix + "_hit"] += int(hit)
        counts[prefix + "_joint"] += int(good and hit)
    return counts


def run(data, paired, probe, out, small):
    part = "first" if small else "all"
    n = 8 if small else 500
    f = paired / "program.val.jsonl"
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or read(probe / "protocol.json")["code"]
        != digest(Path(__file__).with_name("probe_panel_order.py"))
        or read(paired / "paired.json")["val"]["program"]["sha256"] != digest(f)
    ):
        raise ValueError("Wrong supervision")
    tables, stats = inventory(data, paired, small)
    pf = sealed(probe, part)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "small": small,
            "helpers": signature(
                (
                    "audit_prefix_addresses",
                    "train_joint_assignment",
                    "prepare_anonymous",
                    "probe_mate_length",
                )
            ),
            "probe": digest(probe / part / "done.json"),
            "paired": digest(paired / "paired.json"),
            "data": digest(data / "protocol.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, v in enumerate(records(f), 1):
        if i > n:
            break
        obj = json.loads(target_of(v))
        t, truth = ground(obj)
        old = checked(probe, pf, i)
        if old["actions"]["all"] != t or v["split"] != "val":
            raise ValueError("Wrong rank")
        row = {
            "rank": i,
            "source": stamp,
            "novel": old["novel"],
            "unseen": old["unseen"],
        }
        for m, key in (("classes", bytes(strip(t))), ("full", bytes(t))):
            row[m] = dict(grade(t, structure(obj), truth, tables[m].get(key)))
        p = out / f"case_{i:03d}.json"
        record_json(p, row)
        files[p.name] = digest(p)
        rows.append(row)
    if len(rows) != n:
        raise ValueError("Dropped input")
    summary = []
    for group, g in [*groups(rows), ("new_order", [r for r in rows if r["novel"]])]:
        if not g:
            continue
        for k in KEYS:
            values = Counter()
            for r in g:
                values.update(r[k])
            if len(g) == 500 and (
                values["seams"],
                values["modal"],
                values["other"],
            ) != (14266, 129, 2463):
                raise ValueError("Lost relation")
            summary.append(
                {
                    "support": group,
                    "method": k,
                    "n": len(g),
                    **{
                        field: values[field]
                        for field in sorted(set().union(*(r[k] for r in rows)))
                    },
                }
            )
    finish(out, part, files, {"training.csv": stats, "summary.csv": summary})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "paired", "probe", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
