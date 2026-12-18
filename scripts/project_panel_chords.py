"""Apply differential ring closure to matched proposals and solve on blind outputs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import curve_params
from compare_vertex_transfer import inputs
from draw_closed_lengths import factors
from draw_port_stream import checked
from free_boundary_lengths import restore
from marginal_draw import seal
from panel_chord_transfer import FILES, METHODS, named, retrieve
from plan_conditional_links import PILOT, private
from predict_receiver import solve
from predict_stitch_program import digest
from score_coupled_images import displacement
from score_stitch_program import ERRORS, parse_output
from seam_fragments import signature
from train_closed_lengths import project
from train_panel_vectors import construct, topology
from train_reachable_vertex import lengths

from sewable.gen.stitch_program import compact

PLAN = Path("docs/panel-chord-execution.md")
CANDIDATES = "b5589b017e850d8396db4430147699d77a5aa95f125b0222fb578e828aca2b30"


def operator(obj, rules):
    offsets = {}
    counts = []
    params = []
    for p in obj["panels"]:
        offsets[p["name"]] = len(params)
        counts.append(len(p["edges"]))
        params.extend(curve_params(e) for e in p["edges"])

    def edge(v):
        k, i = v
        return offsets[k] + i

    ids = torch.tensor([edge(v) for a, b, _ in obj["stitches"] for v in (a, b)])
    nxt = torch.arange(len(params)) + 1
    for start, n in zip(offsets.values(), counts, strict=True):
        nxt[start + n - 1] = start
    idx = torch.stack([ids, nxt[ids]], dim=1)
    top = topology(counts, idx, len(params))
    kind, c = zip(*params, strict=True)
    k = torch.tensor(kind)[ids]
    controls = torch.tensor(c, dtype=torch.float64)[ids]
    ratio = factors(rules).double()
    if ratio.numel() != len(ids):
        raise ValueError("Incorrect number of goals")

    def close(vertices):
        x = torch.as_tensor(vertices, dtype=torch.float64)
        d = x[nxt] - x
        size = lengths(d[ids], k, controls).reshape(-1, 2)
        goals = project(size, ratio)
        return construct(d, x, idx, k, controls, goals, top).numpy()

    return close


def motion(item, base):
    if item["drawing"]["status"] != "ok":
        return {"start_um": 0, "end_um": 0, "solve_um": 0}
    p = parse_output(compact(item["drawing"]["geometry"]), "geometry")[0]
    start = displacement(base, p)
    sol = item["solution"]
    if sol["status"] != "ok":
        return {"start_um": round(1000 * start), "end_um": 0, "solve_um": 0}
    q = restore(p, **sol["step"])
    step = displacement(p, q)
    final = displacement(base, q)
    if step > 10.00001 or final > start + step + 1e-6:
        raise ValueError("Different solve budget")
    return {
        "start_um": round(start * 1000),
        "end_um": round(final * 1000),
        "solve_um": round(step * 1000),
    }


def revise(obj, vertices, rules):
    panels = []
    pos = 0
    for p in obj["panels"]:
        n = len(p["edges"])
        panels.append({**p, "verts": vertices[pos : pos + n].tolist()})
        pos += n
    if pos != len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("Invalid closure")
    geom = {**obj, "panels": panels}
    try:
        parse_output(compact(geom), "geometry")
    except ERRORS as exc:
        return {
            "drawing": {
                "status": "generation_rejected",
                "reason": str(exc),
                "geometry": geom,
            },
            "solution": {"status": "generation_rejected"},
            "rules": rules,
        }
    d = {"status": "ok", "geometry": geom}
    return {
        "drawing": d,
        "rules": rules,
        "solution": solve(d, {"independent": rules})["independent"],
    }


def make(r, item, names):
    obj = item["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    _, v = named(item, names)
    base = np.concatenate([v[k] for k in names])
    candidates = r["candidates"]
    if not candidates.keys() <= v.keys() or any(
        not np.array_equal(entry["vertices"]["original"], v[k])
        for k, entry in candidates.items()
    ):
        raise ValueError("Different base")
    known = {base.tobytes(): "original"}
    owners = {"original": "original"}
    entries = {}
    stats = {"original": motion(item, p)}
    if candidates:
        close = operator(obj, item["rules"])
        prior = close(base)
    for m in METHODS[1:]:
        x = base
        if candidates:
            raw = np.concatenate(
                [
                    candidates[k]["vertices"][m] if k in candidates else v[k]
                    for k in names
                ]
            )
            if not np.array_equal(raw, base):
                x = base + (close(raw) - prior)
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite proposal")
        owner = known.setdefault(x.tobytes(), m)
        owners[m] = owner
        if owner == m:
            entries[m] = revise(obj, x, item["rules"])
            stats[m] = motion(entries[m], p)
        else:
            stats[m] = stats[owner]
    return {"owners": owners, "entries": entries, "motion": stats}


@torch.no_grad()
def run(root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    a, f = inputs(root / "panel_chord_transfer", "all", "panel_chord_transfer")
    if digest(root / "panel_chord_transfer/all/done.json") != CANDIDATES or any(
        digest(root / k / "all/done.json") != a["sources"][k] for k in src
    ):
        raise ValueError("Archive changed")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "candidates": CANDIDATES,
        "plan": digest(PLAN),
        "sources": a["sources"],
        "helpers": {
            **a["helpers"],
            **signature(
                (
                    "panel_chord_transfer",
                    "train_panel_vectors",
                    "train_closed_lengths",
                    "train_reachable_vertex",
                    "draw_closed_lengths",
                    "predict_receiver",
                    "free_pair_readout",
                    "run_free_boundary",
                    "free_boundary_lengths",
                )
            ),
        },
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: ff[name] for k, (_, ff) in src.items()}
        items = [checked(root / k, ff, i) for k, (_, ff) in src.items()]
        r = checked(root / "panel_chord_transfer", f, i)
        if sig != r["input"]:
            raise ValueError("Case mismatch")
        item = retrieve(items, sig)
        if i in PILOT:
            sol = solve(item["drawing"], {"independent": item["rules"]})["independent"]
            if compact(sol) != compact(item["solution"]):
                raise ValueError("Unable to reproduce original solve")
        data = make(r, item, items[1]["pred"]["program"]["selected"])
        rows.append({"rank": i, "input": sig, "candidate": f[name], **data})
        if first or i % 25 == 0:
            print("projected", i, sum(len(v["entries"]) for v in rows), flush=True)
    seal(root / "project_panel_chords", stamp, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
