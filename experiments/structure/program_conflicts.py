"""Exact conditional coverage of complete numerical instructions and visual exchange."""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from fit_stitch_address_table import config
from predict_stitch_program import digest, read, record_json
from prepare_anonymous import declaration
from train_typed_links import split_label

from experiments.structure import fit_incident_reader as source
from experiments.structure.receiver_joint_choice import fit
from sewable.gen.train import target_of

STUDY = "program_conflicts"
SPEC = Path("docs/program-conflicts.md")
REPS = 10000


def depth(lo, hi):
    """Return a maximum intersecting subset and the best one-coordinate upper bound."""
    n = lo.shape[0]
    if (
        hi.shape != lo.shape
        or not n
        or np.any(hi < lo)
        or not np.isfinite(lo + hi).all()
    ):
        raise ValueError("Invalid boxes")
    best = []
    upper = n

    def visit(ids):
        nonlocal best, upper
        if len(ids) <= len(best):
            return
        a, b = lo[ids], hi[ids]
        bad = np.flatnonzero(a.max(0) > b.min(0))
        if len(bad) == 0:
            best = ids
            return

        def limit(j):
            left = np.sort(a[:, j])
            counts = np.arange(1, len(ids) + 1) - np.searchsorted(
                np.sort(b[:, j]), left, side="left"
            )
            return int(counts.max())

        cap, j = min((limit(j), j) for j in bad)
        if len(ids) == n:
            upper = cap
        if cap <= len(best):
            return
        seen = []
        for endpoint in np.unique(a[:, j]):
            mask = (a[:, j] <= endpoint) & (b[:, j] >= endpoint)
            if int(mask.sum()) <= len(best) or any(
                np.all(~mask | prev) for prev in seen
            ):
                continue
            seen.append(mask)
            visit(ids[mask])
            if len(best) >= cap:
                return

    visit(np.arange(n))
    point = (lo[best].max(0) + hi[best].min(0)) / 2
    if not np.all((lo[best] <= point) & (point <= hi[best])):
        raise ValueError("Invalid joint witness")
    if n <= 10:
        for ids in itertools.combinations(range(n), len(best) + 1):
            if np.all(lo[list(ids)].max(0) <= hi[list(ids)].min(0)):
                raise ValueError("Enumeration beat certificate")
    return best, point, upper


def parse(obj):
    idx = {p["name"]: i for i, p in enumerate(obj["panels"])}
    sizes = tuple(len(p["edges"]) for p in obj["panels"])
    if len(idx) != len(sizes):
        raise ValueError("Duplicate panel")
    labels = source.labels(obj)
    rows = []
    for (a, b, flag), op, (_, r, L) in zip(
        obj["stitches"], obj["relations"], labels, strict=True
    ):
        c, v, _ = declaration(op)
        code = split_label(c, float(np.float32(v)))
        addr = (idx[a[0]], a[1], idx[b[0]], b[1], flag, code)
        rows.append((addr, r, L))
    rows.sort()
    key = (sizes, tuple(x[0] for x in rows))
    vals = []
    for addr, r, L in rows:
        c = addr[-1]
        if c:
            if not (np.isfinite(L) and L > 0 and r >= 0):
                raise ValueError("Invalid numerical observation")
            vals.append((r, 3 * (r + int(c < 3)) / L))
    return key, tuple(idx), np.asarray(vals, dtype=float).reshape(-1, 2)


def groups(paired, n):
    keys = {"rank": defaultdict(list), "named": defaultdict(list)}
    values = []
    total = 0
    for i, item in enumerate(
        itertools.islice(records(paired / "program.train.jsonl"), n)
    ):
        if item["split"] != "train":
            raise ValueError("Unexpected split")
        key, names, v = parse(json.loads(target_of(item)))
        keys["rank"][key].append(i)
        keys["named"][key, names].append(i)
        values.append(v)
        total += len(key[1])
    if len(values) != n or (n == 10000 and total != 301662):
        raise ValueError("Source changed")
    return keys, values


def exchange(x, v, lo, hi, rng):
    n = len(x)
    cosine = x @ x.T
    np.fill_diagonal(cosine, -np.inf)
    choice = cosine.argmax(1)
    if (choice == np.arange(n)).any():
        raise ValueError("Self retrieval")
    ok = np.ones((n, n), bool)
    for j in range(v.shape[1]):
        ok &= (v[None, :, j] >= lo[:, None, j]) & (v[None, :, j] <= hi[:, None, j])
    if not ok.diagonal().all():
        raise ValueError("Original requests lost")
    actual = int(ok[np.arange(n), choice].sum())
    mean = float((ok.sum() - n) / (n - 1))
    if n == 2 or ok.all() or ok.sum() == n:
        null = np.full(REPS, actual)
    else:
        null = np.empty(REPS, dtype=int)
        for start in range(0, REPS, 250):
            p = rng.permuted(np.broadcast_to(np.arange(n), (250, n)), axis=1)
            null[start : start + 250] = ok[p, p[:, choice]].sum(1)
    return choice, actual, mean, null


def summary(key, rows):
    return {
        "key": key,
        "designs": sum(r["n"] for r in rows),
        "groups": len(rows),
        "repeated": sum(r["n"] > 1 for r in rows),
        "repeated_n": sum(r["n"] for r in rows if r["n"] > 1),
        "conflicts": sum(r["conflict"] for r in rows),
        "conflict_n": sum(r["n"] for r in rows if r["conflict"]),
        "single_loss": sum(r["n"] - r["upper"] for r in rows),
        "loss": sum(r["n"] - len(r["members"]) for r in rows),
        "extra_groups": sum(r["upper"] > len(r["members"]) for r in rows),
        "max_size": max(r["n"] for r in rows),
    }


def analyze(keys, values, x):
    rng = np.random.default_rng(1488)
    rows = {}
    by_group = []
    tests = []
    nulls = {k: np.zeros(REPS, dtype=int) for k in ("repeated", "conflict")}
    for key, classes in keys.items():
        reports = []
        for ids in classes.values():
            vals = np.stack([values[i] for i in ids])
            v = vals[:, :, 0]
            lo, hi = v - vals[:, :, 1], v + vals[:, :, 1]
            use, point, cap = depth(lo, hi)
            conflict = len(use) < len(ids)
            row = {
                "ids": [i + 1 for i in ids],
                "n": len(ids),
                "conflict": conflict,
                "upper": cap,
                "members": [ids[i] + 1 for i in use],
                "point": point.tolist(),
            }
            if key == "named" and len(ids) > 1:
                picked, actual, mean, null = exchange(x[ids], v, lo, hi, rng)
                row.update(
                    neighbors=[ids[j] + 1 for j in picked], hits=actual, expected=mean
                )
                nulls["repeated"] += null
                if conflict:
                    nulls["conflict"] += null
            reports.append(row)
        by_group.append(summary(key, reports))
        rows[key] = reports
    for k, null in nulls.items():
        sub = [
            r
            for r in rows["named"]
            if r["n"] > 1 and (k == "repeated" or r["conflict"])
        ]
        n = sum(r["n"] for r in sub)
        hits = sum(r["hits"] for r in sub)
        mu = sum(r["expected"] for r in sub)
        p = (1 + int(np.sum(np.abs(null - mu) >= abs(hits - mu) - 1e-10))) / (REPS + 1)
        low, high = np.quantile(null, [0.025, 0.975])
        tests.append(
            {
                "group": k,
                "groups": len(sub),
                "n": n,
                "hits": hits,
                "expected": round(mu, 6),
                "delta_ppm": round((hits - mu) * 1e6 / max(1, n)),
                "null_lo": float(low),
                "null_hi": float(high),
                "p": round(p, 7),
            }
        )
    return rows, {
        "program_conflicts_bounds.csv": by_group,
        "program_conflicts_exchange.csv": tests,
    }


def run(root, paired, features, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if digest(
        paired / "paired.json"
    ) != source.PAIRED or not root.resolve().is_relative_to(
        (Path.home() / "sim_outputs").resolve()
    ):
        raise ValueError("Wrong study")
    if fit.stamp(root, features, tower, cells, {"paired": source.PAIRED}) != read(
        root / fit.STUDY / "protocol.json"
    ):
        raise ValueError("Different visual features")
    path = root / STUDY
    out = path / ("all" if full else "first")
    if (full and not (path / "first/done.json").exists()) or (
        published and not (out / "done.json").exists()
    ):
        raise ValueError("Missing prior")
    out.mkdir(exist_ok=True, parents=True)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "source": digest(Path(source.__file__)),
        "training": config(paired),
        "vision": digest(root / fit.STUDY / "protocol.json"),
    }
    record_json(path / "protocol.json", tag)
    n = 10000 if full else 128
    keys, values = groups(paired, n)
    print("programs", n, "keys", [len(v) for v in keys.values()], flush=True)
    x, state = fit.reg.visual(features, tower, cells, "train", 10000)
    if any(
        not np.array_equal(
            np.load(root / "regional_fit/all" / (k + ".npy"), allow_pickle=False), v
        )
        for k, v in state.items()
    ):
        raise ValueError("Different standardization")
    x = x[:n].double()
    lengths = x.norm(dim=1, keepdim=True)
    if not torch.all(lengths > 0):
        raise ValueError("Bad feature")
    rows, tables = analyze(keys, values, (x / lengths).numpy())
    source.save_tables(out, tables, published and full)
    record_json(out / "cases.json", rows)
    info = {
        "study": digest(path / "protocol.json"),
        "n": n,
        "cases": digest(out / "cases.json"),
        "tables": {k: digest(out / k) for k in tables},
    }
    record_json(out / "done.json", info)
    print(STUDY, n, digest(out / "done.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "features", "tower", "cells"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
