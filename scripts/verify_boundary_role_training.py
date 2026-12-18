"""Check every training role and median directly from named sewing programs."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from boundary_bundles import encode
from plan_boundary_roles import RoleSearch
from predict_stitch_program import digest, read
from prepare_anonymous import declaration, measured
from probe_mate_length import curve

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of


def roundtrip(g, stats):
    # Recreate the anonymous reader's subtract-centre then add mean of repeated centres.
    panels = []
    for p in g["panels"]:
        v = np.asarray(p["verts"], dtype=float)
        c = v.mean(axis=0)
        offsets = np.repeat(c[None, :], len(v), axis=0)
        new = v - c + offsets.mean(axis=0)
        if not np.allclose(v, new, atol=1e-8, rtol=0):
            raise ValueError("Geometry changed")
        panels.append({**p, "verts": new.tolist()})
    raw = measured(g)
    labels = measured({**g, "panels": panels})
    lookup = {p["name"]: p for p in g["panels"]}
    changed = 0
    for (a, b, _), x, y in zip(g["stitches"], raw, labels, strict=True):
        if x[0] == y[0]:
            continue
        u, v = [float(curve(lookup[k], j).length()) for k, j in (a, b)]
        near = (
            abs(abs(u - v) - 1.0) < 1e-8
            if 0 in (x[0], y[0])
            else abs(max(u, v) / max(0.1, min(u, v)) - 1.1) < 1e-8
        )
        stats["near" if near else "other"] += 1
        stats[x[0], y[0]] += 1
        changed += 1
    stats["designs"] += int(changed > 0)
    return labels


def recover(g, source, stats):
    masks = encode(g)
    port = {}
    amounts = {}
    values = (
        roundtrip(g, stats)
        if source == "measured"
        else map(declaration, g["relations"])
    )
    for (a, b, _), (role, val, _) in zip(g["stitches"], values, strict=True):
        u, v = tuple(a), tuple(b)
        port[u] = role
        port[v] = (0, 2, 1, 4, 3)[role]
        amounts[u] = amounts[v] = float(np.float32(val))
    for k, t in masks.items():
        if len(k) == 1:
            yield k, t, tuple(port[k[0], i] for i, x in enumerate(t) if x), []
        else:
            addresses = [(k[0], i) if flag < 2 else (k[1], j) for i, j, flag in t]
            yield (
                k,
                t,
                tuple(port[a] for a in addresses),
                [amounts[a] for a in addresses],
            )


def check(root, paired, first):
    n = 128 if first else 10000
    path = root / "boundary_role_fit"
    fit = read(path / ("first" if first else "all") / "done.json")
    src = paired / "program.train.jsonl"
    if not (
        fit["source"] == digest(path / "protocol.json")
        and fit["n"] == n
        and digest(paired / "paired.json") == read(path / "protocol.json")["paired"]
        and digest(src) == read(paired / "paired.json")["train"]["program"]["sha256"]
    ):
        raise ValueError("Training inputs changed")
    keys = list(map(tuple, fit["keys"]))
    groups = {k: i for i, k in enumerate(keys)}
    index = {}
    for key, options in zip(keys, fit["vocab"], strict=True):
        for v in options:
            index[key, compact(v)] = len(index)
    solvers = {}
    ids = {}
    selections = {}
    logs = defaultdict(list)
    for arm, menu in fit["menus"].items():
        s = RoleSearch(keys, fit["vocab"], menu)
        ids[arm] = {(p, tuple(t)): j for j, (p, t, _, _) in enumerate(menu)}
        selections[arm] = np.tile(s.offsets[:-1], (n, 1))
        solvers[arm] = s
    count = 0
    stats = Counter()
    stitches = 0
    for i, row in enumerate(islice(records(src), n)):
        if row["split"] != "train":
            raise ValueError("Nontraining program")
        g = json.loads(target_of(row))
        count += 1
        stitches += len(g["stitches"])
        for arm, s in solvers.items():
            for key, v, t, vals in recover(g, arm, stats):
                p = index[key, compact(v)]
                j = ids[arm][p, t]
                selections[arm][i, groups[key]] = j
                if vals:
                    logs[arm, j].append(vals)
    if count != n:
        raise ValueError("Truncated training file")
    print("measured role changes from centering", stats, flush=True)
    for arm, s in solvers.items():
        sel = selections[arm]
        seen = Counter(sel.ravel())
        for j, (_, _, amounts, num) in enumerate(s.menu):
            if seen[j] != num:
                raise ValueError("Different labels")
            if amounts and not np.array_equal(amounts, np.median(logs[arm, j], axis=0)):
                raise ValueError("Different median amounts")
        for start in range(0, n, 64):
            batch = sel[start : start + 64]
            bits = np.zeros((len(s.menu), len(batch)))
            bits[batch.T, np.arange(len(batch))] = 1
            lhs = s.A @ bits
            if np.any(lhs < s.lo[:, None]) or np.any(lhs > s.hi[:, None]):
                raise ValueError("Training solution excluded")
        print(
            arm,
            n,
            stitches,
            len(s.menu),
            s.A.shape[0] - s.ordinary[0].shape[0],
            "verified",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    check(**vars(p.parse_args()))
