"""Measure both closure and final projection against a single pre-existing address map."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from cross_closure_rules import NAMES, drawings
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact

ROOTS = (
    *NAMES,
    "grade_geometry_controls",
    "grade_panel_vectors",
    "cross_closure_rules",
)
ARMS = ("e", "s", "ee", "es", "se", "ss")
PAIRS = (
    ("s", "e"),
    ("es", "ee"),
    ("ss", "se"),
    ("se", "ee"),
    ("ss", "es"),
    ("ss", "ee"),
    ("ee", "e"),
    ("ss", "s"),
)


def subset(op):
    if op[0] == "gather":
        return "modal" if abs(op[3] - 1.1) <= 1e-6 else "nonmodal"
    if op[0] in ("seam_equal", "ease"):
        return op[0]
    raise ValueError("Unknown instruction")


def assess(src, anchor, cross, old):
    ops = anchor["ops"] if anchor else []
    kinds = list(map(subset, ops))
    errors = {m: [] for m in ARMS}
    for name, e in src.items():
        code = name[0]
        if e["drawing"]["status"] == "ok":
            p = parse_output(compact(e["drawing"]["geometry"]), "geometry")[0]
            variants = {code: p}
            for target, sol in (
                (code, e["solution"]),
                ("e" if code == "s" else "s", cross[name]),
            ):
                if sol["status"] != "ok":
                    raise ValueError("Lost projection")
                variants[code + target] = restore(p, **sol["step"])
            for m, q in variants.items():
                errors[m] = [j for j, op in enumerate(ops) if residual(q, op) > 3]
        elif ops:
            raise ValueError("Missing drawing")
        if (
            len(ops) != old[name]["pinned"]
            or kinds.count("nonmodal") != old[name]["nonmodal"]
            or len(errors[code * 2]) != old[name]["pinned_over"]
        ):
            raise ValueError("Wrong anchor")
    return {"kinds": kinds, "errors": errors}


def report(rows):
    changes = []
    for tag, seq in (("all", rows), ("unseen", [r for r in rows if r["unseen"]])):
        if not seq:
            continue
        for kind in ("all", "seam_equal", "ease", "modal", "nonmodal"):
            groups = [
                {j for j, k in enumerate(r["kinds"]) if kind == "all" or kind == k}
                for r in seq
            ]
            for a, b in PAIRS:
                x = [
                    g.intersection(r["errors"][a])
                    for g, r in zip(groups, seq, strict=True)
                ]
                y = [
                    g.intersection(r["errors"][b])
                    for g, r in zip(groups, seq, strict=True)
                ]
                fixed = [len(v - u) for u, v in zip(x, y, strict=True)]
                harmed = [len(u - v) for u, v in zip(x, y, strict=True)]
                changes.append(
                    {
                        "support": tag,
                        "kind": kind,
                        "method": a,
                        "base": b,
                        "n": len(seq),
                        "eligible": sum(bool(g) for g in groups),
                        "matched": sum(map(len, groups)),
                        "before": sum(map(len, y)),
                        "after": sum(map(len, x)),
                        "fixed": sum(fixed),
                        "harmed": sum(harmed),
                        "improved": sum(
                            f > h for f, h in zip(fixed, harmed, strict=True)
                        ),
                        "worse": sum(f < h for f, h in zip(fixed, harmed, strict=True)),
                    }
                )
    return {"moves.csv": changes}


def run(roots, out, first):
    meta, h = zip(
        *(inputs(d, "all", m) for d, m in zip(roots, ROOTS, strict=True)), strict=True
    )
    stamps = [digest(d / "protocol.json") for d in roots]
    hashes = [digest(d / "all/done.json") for d in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or [meta[2]["inputs"][k] for k in (0, 3, 2)] != [stamps[k] for k in (0, 1, 3)]
        or meta[4]["inputs"] != hashes[:2]
    ):
        raise ValueError("Stale source")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": hashes,
            "helpers": {
                **meta[4]["helpers"],
                **meta[2]["helpers"],
                **signature((*ROOTS, "solve_local_seam_graph")),
            },
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "audit_closure_anchors")[1]
    files = {}
    rows = []
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        d, s, g, b, x = [checked(p, z, i) for p, z in zip(roots, h, strict=True)]
        hh = [z[f] for z in h]
        if x["input"] != hh[:2] or [g["input"][k] for k in (0, 3, 2)] != [
            hh[k] for k in (0, 1, 3)
        ]:
            raise ValueError("Wrong image")
        row = {
            "rank": i,
            "source": stamp,
            "input": hh,
            "unseen": g["unseen"],
            **assess(
                drawings(d, s), b["proof"]["late"]["initial"], x["cross"], g["scores"]
            ),
        }
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        if not first and i <= 8 and files[f] != pilot[f]:
            raise ValueError("Pilot drift")
        rows.append(row)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", type=Path, nargs=len(ROOTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
