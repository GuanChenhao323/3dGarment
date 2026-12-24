"""Measure which independent reference requests lie outside the available estimates."""

import argparse
import math
from pathlib import Path

from experiments.structure import amount_stratum as direction
from experiments.structure import grade_conditional_cells as cells
from experiments.structure import grade_conditional_image_amount as projected

old = projected.old
model = projected.model
STUDY = "conditional_amount_coverage"
SPEC = Path("docs/conditional-amount-coverage.md")
BASE = ("original", "fixed", "lookup", "geometry")
FULL = (*BASE, "cells", "projected")


def classify(candidates, r, y):
    if (
        not candidates
        or not all(math.isfinite(z) for z in (*candidates, r, y))
        or r <= 1
        or y < 0
    ):
        raise ValueError("Bad interval")
    hits = [int(abs(z - r) * y / r <= 3) for z in candidates]
    left = min(candidates)
    right = max(candidates)
    below = int(r < left and (left - r) * y / r > 3)
    above = int(r > right and (r - right) * y / r > 3)
    if any(hits) and (above or below):
        raise ValueError("Lost an exact candidate")
    return hits, below, above


def collect(names, requests):
    good = dict.fromkeys(names, 1)
    missing = below = above = 0
    for v, r, y in requests:
        hits, lo, hi = classify([v[k] for k in names], r, y)
        for k, h in zip(names, hits, strict=True):
            good[k] *= h
        missing += int(not any(hits))
        below += lo
        above += hi
    return {
        **good,
        "source": int(any(good.values())),
        "exact": int(missing == 0),
        "interval": int(below + above == 0),
        "missed": missing,
        "below": below,
        "above": above,
    }


def verify_grades(z, pr, cr):
    for k in FULL:
        row, member = (
            (pr, "image") if k == "projected" else (cr, "image" if k == "cells" else k)
        )
        if z[k] != row["scores"][member]["complete"]:
            raise ValueError("Changed single source grade")
    for k in BASE:
        if pr["scores"][k] != cr["scores"][k]:
            raise ValueError("Control drift")


def evaluate(items, ref):
    raw, loc, s, mag, pred, cell, pr, cr = items
    if (
        pr["directed"] != s["sides"]
        or cr["directed"] != s["sides"]
        or bool(loc["scores"]) != bool(s["order"])
    ):
        raise ValueError("Stratum")
    cells.cells.same(pred["pred"], cell["pred"])
    z = {
        "separated": int(s["group"] == "separated"),
        "directed": s["sides"],
        "eligible": s["order"],
        "gain": 0,
        "loss": 0,
        "first": 0,
        "corrected": 0,
        "requests": 0,
    }
    requests = []
    if z["directed"]:
        a = mag["scores"]["predicted"]["combined"]
        b = mag["scores"]["direction"]["combined"]
        z.update(gain=int(b > a), loss=int(b < a), first=a, corrected=b)
        gt, decl = projected.src.base.reference(ref)
        m = {tuple(a): tuple(b) for a, b in loc["addresses"]}
        links = raw["drawings"][raw["owners"]["joint"]]["free"]["drawing"]["geometry"][
            "stitches"
        ]
        for l, t in zip(pred["pred"], cell["pred"], strict=True):
            link = links[t["stitch"]]
            u, v = (m[tuple(link[j])] for j in (t["side"], 1 - t["side"]))
            op = decl.seam_relation_for_stitch(u, v)
            if (
                op.type != "gather"
                or tuple(op.args["a"]) != u
                or tuple(op.args["b"]) != v
            ):
                raise ValueError("Donor drift")
            values = {k: t["values"][k] for k in BASE}
            values.update(cells=t["values"]["image"], projected=l["values"]["image"])
            requests.append((values, op.args["r"], gt.edge(v).length()))
        if len(requests) != cr["target"]:
            raise ValueError("Lost target")
        z["requests"] = len(requests)
    for name, keys in (("base", BASE), ("full", FULL)):
        v = collect(keys, requests)
        if not z["directed"]:
            v = dict.fromkeys(v, 0)
        z[name] = v
    verify_grades(z["full"], pr, cr)
    return z


def decision(s, g):
    exact = s["exact"] >= 10 and g["exact"] >= 7
    blend = not exact and s["interval"] >= 10 and g["interval"] >= 7
    return {
        "select": int(exact),
        "interpolate": int(blend),
        "new": int(not exact and not blend),
    }


def tables(rows):
    groups = {
        "all": rows,
        "separated": [r for r in rows if r["separated"]],
        "directed": [r for r in rows if r["separated"] and r["directed"]],
        "gain": [r for r in rows if r["gain"]],
    }
    if (
        list(map(len, groups.values())) != [500, 296, 70, 13]
        or sum(r["directed"] for r in rows) != 212
    ):
        raise ValueError("Population drift")
    if any(r["loss"] or (r["gain"] and not r["separated"]) for r in rows):
        raise ValueError("S212 gains changed")
    out = []
    stats = {}
    for name, seq in groups.items():
        for source in ("base", "full"):
            vals = {
                k: sum(r[source].get(k, 0) for r in seq)
                for k in (
                    *FULL,
                    "source",
                    "exact",
                    "interval",
                    "missed",
                    "below",
                    "above",
                )
            }
            if (
                not vals["source"]
                <= vals["exact"]
                <= vals["interval"]
                <= sum(r["directed"] for r in seq)
            ):
                raise ValueError("Invalid nesting")
            stats[name, source] = vals
            out.append(
                {
                    "group": name,
                    "bank": source,
                    "n": len(seq),
                    "directed": sum(r["directed"] for r in seq),
                    "requests": sum(r["requests"] for r in seq),
                    **vals,
                }
            )
    gate = decision(stats["separated", "full"], stats["gain", "full"])
    return {"amount_coverage_bounds.csv": out, "amount_coverage_gate.csv": [gate]}


def run(root, paired, refs, pgrade, cgrade, published):
    old.private(root)
    pr = old.read(root / projected.STUDY / "protocol.json")
    cr = old.read(root / cells.STUDY / "protocol.json")
    if any(
        s["refs"] != old.digest(refs)
        or s["paired"] != old.digest(paired / "paired.json")
        for s in (pr, cr)
    ):
        raise ValueError("Changed cohort")
    src = projected.src
    sources = {
        k: src.ARCHIVES[k]
        for k in ("draw", "closure_localization", "gather_separation")
    }
    for k, h in src.ARCHIVES.items():
        if any(r["archives"][k] != h for r in (pr, cr)):
            raise ValueError("Changed parents")
    sources[src.STUDY] = direction.ARCHIVE
    for k, s in (("conditional_image_amount/full", pr), ("conditional_cells/full", cr)):
        sources[k] = s["archives"][k]
    sources[projected.STUDY] = pgrade
    sources[cells.STUDY] = cgrade
    arc = [(root / k, old.bind(root / k, h)) for k, h in sources.items()]
    out = root / STUDY
    tag = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": sources,
        "refs": pr["refs"],
        "paired": pr["paired"],
        "modules": [
            old.digest(Path(m.__file__))
            for m in (src, cells, projected, old, model, direction, cells.cells)
        ],
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", tag)
    if old.read(out / "protocol.json") != tag:
        raise ValueError("Changed protocol")
    cohort = old.cohort(paired, refs)
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            items = [old.checked(p, idx, i) for p, idx in arc]
            if (
                items[3]["input"][1:] != sig[:3]
                or items[6]["input"][1:] != sig[:3] + [sig[4]]
                or items[7]["input"][1:] != sig[:3] + [sig[5]]
            ):
                raise ValueError("Receipt drift")
            z = evaluate(items, cohort[i - 1])
            rows.append({"rank": i, "input": sig, **z})
            if i % 100 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("pgrade", "cgrade"):
        cli.add_argument(k)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
