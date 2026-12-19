"""Recheck substitution minima with the untouched matcher and target-aware margins."""

import argparse
from pathlib import Path

import numpy as np
from anonymous_pattern import plan
from assignment_substitution import ARMS, costs, minimum, optimum, required_edges
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_exact_witness import pairs, store_rows
from draw_port_stream import checked
from plan_conditional_links import private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature

from sewable.eval.metrics import _geoms, chamfer_2d
from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact

SPEC = Path("docs/assignment-ties.md")
LOCK = "dc472bacd2771c39a5beb09e0991bfe66439b9f3c4a7e65b9a7795d526e2fa62"
TOL = 1e-8
REASONS = ("complete", "target", "source", "mixed", "other", "excess", "edge")


def robust(c, d, forced):
    w = np.minimum(0.1, 0.01 * d)
    return minimum(c - w, d - w, forced)


def inspect(p, gt, h, names, c, d, ids):
    q = p.copy()
    keys = list(p.panels)
    for i in ids:
        k = keys[i]
        v = gt.panels[names[k]].copy()
        v.name = k
        q.panels[k] = v
    g, info = intent_transfer(q, gt, h)
    hits = len(matched_ops(g))
    mapping = {k: t for k, t, _ in info["matching"]["pairs"]}
    inv = {v: i for i, v in enumerate(names[k] for k in keys)}
    perm = [inv[mapping[k]] for k in keys]
    a = c.copy()
    a[ids] = d[ids]
    actual = sum(v for _, _, v in info["matching"]["pairs"])
    excess = float(np.trace(a) - actual)
    if abs(actual - optimum(a)) > TOL or excess > 1e-6 or excess < -TOL:
        raise ValueError("Wrong assignment")
    moved = [[i, j] for i, j in enumerate(perm) if i != j]
    target = [bool(d[i, j] <= TOL) for i, j in moved]
    geom = _geoms(q, 2.0, "centroid")
    source = [chamfer_2d(geom[i].samples, geom[j].samples) <= TOL for i, j in moved]
    if hits == len(p.stitches):
        why = "complete"
    elif excess > TOL:
        why = "excess"
    elif not moved:
        why = "edge"
    elif all(target):
        why = "target"
    elif all(source):
        why = "source"
    elif all(x or y for x, y in zip(target, source, strict=True)):
        why = "mixed"
    else:
        why = "other"
    return {
        "ids": ids,
        "excess": excess,
        "matched": hits,
        "reason": why,
        "moved": moved,
        "target": target,
        "source": source,
    }


def evaluate(items, ref):
    old, w, a, _ = items
    gt, h = reference(ref)
    names = dict(zip(plan(a["actions"]["direct"])[0], sorted(gt.panels), strict=True))
    out = {}
    for k in ARMS:
        prior = old["result"][k]
        if prior["scores"]["original"]["complete"]:
            continue
        p = parse_output(compact(w["drawings"][k]["geometry"]), "geometry")[0]
        c, d = costs(p, gt, names)
        forced = required_edges(p, gt, names)
        if forced != prior["forced"] or minimum(c, d, forced) != prior["joint"]:
            raise ValueError("Changed minimum")
        base = inspect(p, gt, h, names, c, d, prior["joint"])
        ids = robust(c, d, forced)
        if base["matched"] != prior["scores"]["joint"]["matched"] or len(ids) < len(
            prior["joint"]
        ):
            raise ValueError("Different judgment")
        out[k] = {
            "weak": base,
            "margin": base
            if ids == prior["joint"]
            else inspect(p, gt, h, names, c, d, ids),
        }
    return out


def tables(rows):
    records = []
    for flag, tag in ((True, "novel"), (False, "familiar")):
        for k in ARMS:
            group = [
                r["result"][k] for r in rows if r["novel"] == flag and k in r["result"]
            ]
            for m in ("weak", "margin"):
                choices = [r[m] for r in group]
                c = {t: sum(v["reason"] == t for v in choices) for t in REASONS}
                if sum(c.values()) != len(choices):
                    raise ValueError("Unknown case")
                records.append(
                    dict(
                        support=tag,
                        drawing=k,
                        method=m,
                        n=len(choices),
                        **c,
                        panels=sum(len(v["ids"]) for v in choices),
                        small=sum(
                            len(v["ids"]) <= 2 and v["reason"] == "complete"
                            for v in choices
                        ),
                        changed=sum(
                            len(r[m]["ids"]) != len(r["weak"]["ids"]) for r in group
                        ),
                        gain=sum(
                            r[m]["reason"] == "complete"
                            and r["weak"]["reason"] != "complete"
                            for r in group
                        ),
                        loss=sum(
                            r[m]["reason"] != "complete"
                            and r["weak"]["reason"] == "complete"
                            for r in group
                        ),
                        max_excess_nm=round(
                            max(abs(v["excess"]) for v in choices) * 1e6
                        ),
                    )
                )
    return {"subties_scores.csv": records}


def run(root, paired, refs, first, published):
    private(root)
    names = {
        "assignment_substitution": "assignment_substitution",
        "witness_closure": "witness_closure",
        "exact_witness": "draw_exact_witness",
        "full_incidence": "full_incidence",
    }
    src = {k: inputs(root / k, "all", s) for k, s in names.items()}
    prev = src["assignment_substitution"][0]
    if (
        digest(root / "assignment_substitution/all/done.json") != LOCK
        or any(
            prev["sources"][k] != digest(root / k / "all/done.json")
            for k in names
            if k != "assignment_substitution"
        )
        or digest(refs) != src["exact_witness"][0]["refs"]
        or digest(paired / "paired.json") != src["exact_witness"][0]["paired"]
    ):
        raise ValueError("Wrong source")
    out = root / "assignment_ties"
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "parent": LOCK,
        "plan": digest(SPEC),
        "helpers": {**prev["helpers"], **signature(tuple(names.values()))},
        "modules": {
            k: digest(Path("sewable/eval") / (k + ".py"))
            for k in ("metrics", "sewability")
        },
    }
    if published:
        saved, idx = inputs(out, "all", Path(__file__).stem)
        if saved != meta:
            raise ValueError("Changed protocol")
    truth = cohort(paired, refs)
    order = pairs(root, src["full_incidence"][1], truth)
    rows = []
    for j, (u, v) in enumerate(order[:2] if first else order):
        for i in (u, v):
            name = f"case_{i:03d}.json"
            sig = {k: f[name] for k, (_, f) in src.items()}
            items = [checked(root / k, f, i) for k, (_, f) in src.items()]
            if any(
                items[0]["input"][k] != sig[k]
                for k in names
                if k != "assignment_substitution"
            ) or items[0]["novel"] != (i == u):
                raise ValueError("Changed source")
            row = {
                "rank": i,
                "novel": i == u,
                "input": sig,
                "result": evaluate(items, truth[i - 1]),
            }
            if published and checked(out, idx, i) != {
                **row,
                "source": digest(out / "protocol.json"),
            }:
                raise ValueError("Changed assignment")
            rows.append(row)
        if first or (j + 1) % 10 == 0:
            print(j + 1, flush=True)
    report = {} if first else tables(rows)
    if not published:
        store_rows(out, meta, rows, first, report)
    for k, v in report.items():
        if (
            published
            and not render(v)
            == (out / "all" / k).read_bytes()
            == (Path("reports") / k).read_bytes()
        ):
            raise ValueError("Changed report")
        print(k, digest(out / "all" / k))
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
