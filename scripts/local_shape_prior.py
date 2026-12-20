"""Apply a local training covariance to vertices on a generated boundary."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_stitch_address_table import config
from marginal_draw import seal
from panel_role_projection import layouts
from plan_conditional_links import PILOT, private
from predict_free_panel_roles import FILE, FROZEN, PAIRING, SRC, transformed
from predict_stitch_program import digest
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from stitch_topology import structure

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

PLAN = Path("docs/local-shape-prior.md")
SEED = "1212"
METHODS = ("geometry", "role")


def unit(x):
    v = x - x.mean(0)
    r = float(np.linalg.norm(v) / np.sqrt(len(x)))
    if not np.isfinite(r):
        raise ValueError("Invalid boundary")
    return v / max(r, 1e-12), r


def keys(obj, ops):
    for p, (key, starts, labels) in zip(
        obj["panels"], layouts(structure(obj), ops), strict=True
    ):
        shifts = {j: labels[j:] + labels[:j] for j in starts}
        role = min(shifts.values())
        yield (
            p,
            ((key, starts), ((key, role), [j for j in starts if shifts[j] == role])),
        )


def catalog(stream):
    tables = [defaultdict(list), defaultdict(list)]
    for obj, ops in stream:
        for p, options in keys(obj, ops):
            a, r = unit(np.asarray(p["verts"], dtype=float))
            if r <= 1e-12:
                continue
            for lut, (key, starts) in zip(tables, options, strict=True):
                lut[key].append(np.stack([np.roll(a, -j, axis=0) for j in starts]))
    return [{k: np.stack(v) for k, v in lut.items() if len(v) >= 8} for lut in tables]


def train(paired):
    seen = set()
    for row in records(paired / "program.train.jsonl"):
        if row["split"] != "train" or row["design_id"] in seen:
            raise ValueError("Training split")
        seen.add(row["design_id"])
        v = json.loads(target_of(row))
        yield v, v["relations"]
    if len(seen) != 10000:
        raise ValueError("Training population")


def shrink(query, bank):
    # Each row holds the admissible rotations of one source panel.
    delta = bank - query
    cost = np.einsum("ijkl,ijkl->ij", delta, delta)
    align = cost.argmin(1)
    chosen = np.argsort(cost[np.arange(len(bank)), align], kind="stable")[:32]
    data = bank[chosen, align[chosen]].reshape(len(chosen), -1)
    mean = data.mean(0)
    v = data - mean
    cov = v.T @ v / (len(v) - 1)
    noise = 0.05**2
    residual = query.ravel() - mean
    return query - noise * np.linalg.solve(
        cov + noise * np.eye(len(mean)), residual
    ).reshape(query.shape)


def estimate(x, bank, starts):
    center = x.mean(0)
    v, r = unit(x)
    if r <= 1e-12:
        return x.copy()
    ys = [np.roll(shrink(np.roll(v, -j, axis=0), bank), j, axis=0) for j in starts]
    out, r1 = unit(np.mean(ys, axis=0))
    return out * r + center if r1 > 1e-12 else x.copy()


def revise(obj, ops, tables):
    panels = {k: [] for k in METHODS}
    support = Counter()
    for p, options in keys(obj, ops):
        x = np.asarray(p["verts"], float)
        y = x
        avail = "none"
        for method, lut, (key, starts) in zip(METHODS, tables, options, strict=True):
            if key in lut:
                y = estimate(x, lut[key], starts)
                avail = method
            if (
                not np.allclose(y.mean(0), x.mean(0), atol=1e-7, rtol=0)
                or abs(unit(y)[1] - unit(x)[1]) > 1e-7
            ):
                raise ValueError("Changed scale or centroid")
            panels[method].append({**p, "verts": y.tolist()})
        support[avail] += 1
    return {m: {**obj, "panels": q} for m, q in panels.items()}, dict(support)


def make(d, tables, pilot):
    e = d["entries"][d["runs"][SEED]["original"]]
    original = d["drawings"][e["draft"]]
    if original["status"] != "ok":
        return {"drawings": {m: original for m in METHODS}, "support": {}}
    obj = original["geometry"]
    variants, counts = revise(obj, e["rules"], tables)
    if pilot:
        changed, c = revise(transformed(obj), e["rules"], tables)
        if c != counts:
            raise ValueError("Changed support")
        for m in METHODS:
            for p, q in zip(
                changed[m]["panels"], transformed(variants[m])["panels"], strict=True
            ):
                if not np.allclose(p["verts"], q["verts"], atol=1e-6, rtol=0):
                    raise ValueError("Cyclic dependence")
    drawings = {}
    for m, g in variants.items():
        try:
            parse_output(compact(g), "geometry")
            drawings[m] = {"status": "ok", "geometry": g}
        except ERRORS as ex:
            drawings[m] = {
                "status": "generation_rejected",
                "reason": str(ex),
                "geometry": g,
            }
    return {"drawings": drawings, "support": counts}


def run(root, paired, first, published):
    private(root)
    folder = root / SRC
    meta, idx = inputs(folder, "all", FILE)
    cfg = config(paired)
    if (
        digest(folder / "all/done.json") != FROZEN
        or cfg["paired"] != PAIRING
        or meta["paired"] != PAIRING
    ):
        raise ValueError("Changed training or drawing")
    out = root / "shape_prior_draw"
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "panel_role_projection",
                "find_minimum_panel_ports",
                "fragment_cover",
                "audit_ordered_instructions",
                "predict_free_panel_roles",
                "score_stitch_program",
                "stitch_topology",
                "marginal_draw",
                "compare_vertex_transfer",
                "draw_port_stream",
            )
        ),
        "train": cfg,
        "draw": FROZEN,
        "plan": digest(PLAN),
    }
    tables = catalog(train(paired))
    rows = []
    c = Counter()
    for i in PILOT if first else range(1, 501):
        d = checked(folder, idx, i)
        r = make(d, tables, i in PILOT)
        c.update(r["support"])
        rows.append({"rank": i, "input": idx[f"case_{i:03d}.json"], **r})
    print("pools", list(map(len, tables)), "panels", dict(c))
    if not published:
        seal(out, stamp, rows, first)
    part = "first" if first else "all"
    info, files = inputs(out, part, Path(__file__).stem)
    if info != stamp:
        raise ValueError("Different generation")
    for r in rows:
        if checked(out, files, r["rank"]) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed drawing")
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired"):
        p.add_argument(k, type=Path)
    opts = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        opts.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
