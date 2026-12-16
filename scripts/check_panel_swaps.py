"""Diagnose the saved incidence witness without replacing the published matcher."""

import argparse
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_conditional_links import STRATA
from match_witness import EPS, assign, total
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from train_relative_outlines import neighbors, supports

from sewable.eval.metrics import _geoms, chamfer_2d
from sewable.gen.stitch_program import compact

SOURCES = {
    "edge_gap_v2": "audit_edge_assignment",
    "intent_degrees": "trace_plan_rules",
    "draw": "draw_conditional_links",
    "grade_outlines": "grade_relative_outlines",
}
REASONS = ("wrong", "complete", "panel", "edge", "tied", "limited")


def cycles(old, new):
    if sorted(old) != sorted(new) or len(set(old)) != len(old):
        raise ValueError("Not a permutation")
    nxt = dict(zip(old, new, strict=True))
    parts = []
    while nxt:
        start = next(iter(nxt))
        i = start
        part = []
        while i in nxt:
            part.append(i)
            i = nxt.pop(i)
        if i != start:
            raise ValueError("Broken cycle")
        if len(part) > 1:
            parts.append(part)
    return parts


def describe(old, new, edge_gap, pred, target):
    parts = cycles(old, new)
    n = sum(map(len, parts))
    if n < 2:
        raise ValueError("Expected a strict panel mismatch")
    pair = n == 2
    clean = edge_gap <= EPS
    near = inverted = False
    dot = None
    if pair:
        a, b = parts[0]
        i, j = neighbors(target, [len(target)])
        near = bool(((i == a) & (j == b) | (i == b) & (j == a)).any())
        u, v = new.index(a), new.index(b)
        dot = float((pred[u] - pred[v]) @ (target[a] - target[b]))
        inverted = dot < -1e-6
    counts = {
        "moved": n,
        "cycles": len(parts),
        "multi": int(len(parts) > 1),
        "long": int(any(len(p) > 2 for p in parts)),
        "edge_excess": int(not clean),
        "swap": int(pair),
        "swap_clean": int(pair and clean),
        "neighbor": int(pair and clean and near),
        "reversed": int(pair and clean and near and inverted),
        "clean_reversed": int(pair and clean and inverted),
    }
    return counts, {"parts": parts, "near": near, "dot": dot, "old": old, "new": new}


def signature_matrix(p, panels):
    xy = [
        torch.as_tensor(p.panels[g.name].vertices, dtype=torch.float32) for g in panels
    ]
    idx = torch.arange(len(xy)).repeat_interleave(torch.tensor(list(map(len, xy))))
    return supports(torch.cat(xy), idx, len(xy))


def inspect(data, ref):
    d = data["draw"]
    item = d["drawings"][d["owners"]["joint"]]["entries"]["separate"]
    p = parse_output(compact(item["drawing"]["geometry"]), "geometry")[0]
    truth = reference(ref)[0]
    z = data["edge_gap_v2"]["results"]["joint"]["proof"]
    left, right = [_geoms(t, 2.0, "centroid") for t in (p, truth)]
    c = np.array([[chamfer_2d(a.samples, b.samples) for b in right] for a in left])
    assignment = assign(c)
    old = [dict(assignment)[i] for i in range(len(left))]
    idx = {g.name: i for i, g in enumerate(right)}
    new = [idx[z["mapping"][g.name]] for g in left]
    gap = total(c, enumerate(new)) - total(c, assignment)
    if abs(gap - z["panel_gap"]) > EPS or gap <= EPS:
        raise ValueError("Different assignment gap")
    return describe(
        old,
        new,
        z["edge_gap"],
        signature_matrix(p, left),
        signature_matrix(truth, right),
    )


def tables(rows, first):
    out = []
    for tag, n in STRATA.items():
        g = [r for r in rows if tag in r["tags"]]
        if not first and len(g) != n:
            raise ValueError("Changed cohort")
        if not g:
            continue
        for reason in REASONS:
            part = [r for r in g if r["reason"] == reason]
            if not first and reason == "panel" and tag == "all" and len(part) != 103:
                raise ValueError("Missing panel cases")
            row = {"support": tag, "method": reason, "n": len(part)}
            for f in (
                "moved",
                "cycles",
                "multi",
                "long",
                "edge_excess",
                "swap",
                "swap_clean",
                "neighbor",
                "reversed",
                "clean_reversed",
                "individual",
                "relative",
                "both",
            ):
                row[f] = sum(r["counts"].get(f, 0) for r in part)
            out.append(row)
    return {"scores.csv": out}


def run(paired, refs, root, first):
    torch.set_num_threads(1)
    private(root)
    meta, files = {}, {}
    for k, v in SOURCES.items():
        meta[k], files[k] = inputs(root / k, "all", v)
    h = digest(paired / "paired.json")
    ref_hash = digest(refs)
    if any(
        meta[k]["paired"] != h or meta[k]["refs"] != ref_hash
        for k in SOURCES
        if k != "draw"
    ) or meta["intent_degrees"]["sources"]["draw"] != digest(
        root / "draw/all/done.json"
    ):
        raise ValueError("Data changed")
    out = root / "panel_swaps"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "plan": digest(Path("docs/panel-swap-test.md")),
            "sources": {k: digest(root / k / "all/done.json") for k in SOURCES},
            "paired": h,
            "refs": digest(refs),
            "helpers": {
                **{k: v for m in meta.values() for k, v in m["helpers"].items()},
                **signature(
                    (*SOURCES.values(), "train_relative_outlines", "match_witness")
                ),
            },
            "modules": meta["edge_gap_v2"]["modules"],
        },
    )
    stamp = digest(out / "protocol.json")
    prev = None if first else inputs(out, "first", "check_panel_swaps")[1]
    truth = cohort(paired, refs)
    rows = []
    saved = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, f in files.items()}
        data = {k: checked(root / k, files[k], i) for k in SOURCES}
        gap = data["edge_gap_v2"]
        score = data["grade_outlines"]
        intent = data["intent_degrees"]
        if (
            gap["input"] != sig["intent_degrees"]
            or intent["input"]["draw"] != sig["draw"]
            or score["input"][1] != sig["draw"]
            or gap["tags"] != score["tags"]
        ):
            raise ValueError("Changed case")
        reason = gap["results"]["joint"]["reason"]
        z = score["results"]
        if (
            reason not in REASONS
            or z["free"]["complete"] != int(reason == "complete")
            or z["free"]["matched"] != intent["results"]["joint"]["matched"]
        ):
            raise ValueError("Baseline changed")
        counts, proof = inspect(data, truth[i - 1]) if reason == "panel" else ({}, None)
        a, b = [z[k]["complete"] for k in ("individual", "relative")]
        counts.update(individual=a, relative=b, both=a * b)
        row = {
            "rank": i,
            "source": stamp,
            "tags": gap["tags"],
            "input": sig,
            "reason": reason,
            "counts": counts,
            "proof": proof,
        }
        if prev and i in PILOT and checked(out, prev, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", saved, tables(rows, first))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
