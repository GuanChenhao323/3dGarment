"""Measure paired chord exposure within and across boundary changes."""

import argparse
from pathlib import Path

import numpy as np
import torch
from check_plan_evidence import render
from predict_stitch_program import digest, read, record_json

from experiments.structure import audit_exposed_fit as audit

trainer = audit.trainer
support = trainer.support
STUDY = "chord_context"


def free_counts(size, ports):
    ids = sorted(ports)
    if not ids or ids[0] < 0 or ids[-1] >= size or len(set(ids)) != len(ids):
        raise ValueError("Invalid port sequence")
    return {u: v - u - 1 for u, v in zip(ids, ids[1:] + [ids[0] + size], strict=True)}


def classify(src, dst, mapping, order):
    if (
        len(src) != len(dst)
        or len(set(mapping.values())) != len(order)
        or set(order) != set(mapping.values())
    ):
        raise ValueError("Incomplete transport")
    pos = {k: i for i, k in enumerate(order)}
    seen = set()
    rows = []
    for i, (k, n) in enumerate(src.items()):
        ports = {t: v for (name, t), v in mapping.items() if k == name}
        (target,) = {v[0] for v in ports.values()}
        if target in seen:
            raise ValueError("Split reference")
        seen.add(target)
        left = free_counts(n, ports)
        right = free_counts(dst[target], [v[1] for v in ports.values()])
        change = any(left[u] != right[v] for u, (_, v) in ports.items())
        shift = i != list(dst).index(target) or any(
            u != v for u, (_, v) in ports.items()
        )
        rows.append((change, shift, [pos[p] for p in ports.values()]))
    if not any(r[0] for r in rows):
        raise ValueError("Unexpected exact subdivision")
    return rows


def measure(row, tokens, sample):
    mapping = {tuple(a): tuple(b) for a, b in row["targets"]}
    panels = classify(
        support.shape(row["actions"])[0],
        support.shape(tokens)[0],
        mapping,
        trainer.rows(tokens)[0],
    )
    first = next(i for i, t in enumerate(panels) if t[0])
    a, b = [sample[k][1] for k in trainer.ARMS]
    for i, (change, shift, ids) in enumerate(panels):
        phase = (
            ("first" if i == first else "later")
            if change
            else ("before" if i < first else "after")
        )
        x, y = a[ids], b[ids]
        u, v = x.norm(dim=1), y.norm(dim=1)
        yield {
            "rank": row["rank"],
            "phase": phase,
            "kind": "changed" if change else "unchanged",
            "address": "changed" if change else ("shift" if shift else "stable"),
            "quartile": "q" + str(1 + i * 4 // len(panels)),
            "position": i + 1,
            "ports": len(ids),
            "teacher": float(u.sum()),
            "exposed": float(v.sum()),
            "move": float((x - y).norm(dim=1).sum()),
            "gap": float((v - u).sum()),
        }


def summary(items):
    n = sum(t["ports"] for t in items)
    d = {}
    for r in items:
        d[r["rank"]] = d.get(r["rank"], 0) + r["gap"]
    return {
        "garments": len(d),
        "positive": sum(v > 1e-7 for v in d.values()),
        "negative": sum(v < -1e-7 for v in d.values()),
        "panels": len(items),
        "ports": n,
        "increase_um": round(1000 * sum(max(t["gap"], 0) for t in items)),
        **{
            k + "_um": round(1000 * sum(t[k] for t in items) / max(1, n))
            for k in ("teacher", "exposed", "move", "gap")
        },
    }


def tables(items):
    spec = {
        "kind": ["changed", "unchanged"],
        "phase": ["before", "first", "after", "later"],
        "address": ["stable", "shift", "changed"],
        "quartile": ["q1", "q2", "q3", "q4"],
    }
    rows = [{"axis": "all", "group": "all", **summary(items)}]
    total = sum(max(t["gap"], 0) for t in items)
    gate = {}
    for axis, groups in spec.items():
        for k in groups:
            sub = [t for t in items if t[axis] == k]
            r = summary(sub)
            rows.append({"axis": axis, "group": k, **r})
            if axis == "kind":
                gate[k] = int(
                    total > 0
                    and 3 * sum(max(t["gap"], 0) for t in sub) >= 2 * total
                    and sum(t["gap"] for t in sub) > r["ports"]
                    and r["positive"] * 2 > r["garments"]
                )
    first = [t["position"] for t in items if t["phase"] == "first"]
    gate["median_first_x2"] = round(2 * float(np.median(first)))
    gate["first_panel"] = first.count(1)
    return {"chord_location": rows, "chord_context_gate": [gate]}


@torch.no_grad()
def run(features, data, serial, plain, relations, prior, root, receipt, published):
    samples, _, ranks, _ = audit.replay(
        features, data, serial, plain, relations, prior, root, receipt
    )
    plans = read(root / support.STUDY / "all/plans.json")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        ids = f["offsets"]
        seq = f["steps"][:, 0]
    items = []
    for rank, sample in zip(ranks, samples, strict=True):
        tokens = seq[ids[rank - 1] : ids[rank]].tolist()
        items.extend(measure(plans[rank - 1], tokens, sample))
    if sum(t["ports"] for t in items) != 7444:
        raise ValueError("Lost port")
    reports = tables(items)
    d = root / STUDY / "all"
    if not published:
        d.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, buf in [
        ("panels.csv", render(items)),
        *((k + ".csv", render(v)) for k, v in reports.items()),
    ]:
        f = d / name
        if not published and not f.exists():
            f.write_bytes(buf)
        if f.read_bytes() != buf or (
            published
            and name != "panels.csv"
            and Path("reports", name).read_bytes() != buf
        ):
            raise ValueError("Table drift")
        files[name] = digest(f)
    info = {
        "fit": receipt,
        "files": files,
        "code": [
            digest(Path(p)) for p in (__file__, audit.__file__, "docs/chord-context.md")
        ],
    }
    f = d / "done.json"
    if not published and not f.exists():
        record_json(f, info)
    if read(f) != info:
        raise ValueError("Receipt drift")
    print(digest(f), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "relations", "prior", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
