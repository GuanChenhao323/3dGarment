"""At the original Free addresses, trace each declared length through construction."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_material_choice import ARMS
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_stitch_vertex import sealed
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from train_material_choice import AXIS

from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import compact

SOURCES = {
    "draw": "draw_conditional_links",
    "grade_outlines": "grade_relative_outlines",
    "curve_grade": "grade_curve_assignment",
    "material_draw": "draw_material_choice",
}
STAGES = ("ideal", "closed", "final")
KINDS = ("seam_equal", "ease", "gather")
CONTRAST = ("free", "measured", "median")
STRATA = ("all", *KINDS, "changed", "presence", "direction", "amount")
RAYS = np.ones((1 + len(AXIS) * 2, 2))
RAYS[1 : 1 + len(AXIS), 0] = 1 / AXIS.numpy()
RAYS[1 + len(AXIS) :, 1] = 1 / AXIS.numpy()


def lattice(before):
    s = np.asarray(before, float)
    if s.ndim != 2 or s.shape[1] != 2 or not np.isfinite(s).all() or (s < 0).any():
        raise ValueError("Invalid proposed lengths")
    return ((s @ RAYS.T) / (RAYS**2).sum(axis=1))[:, :, None] * RAYS


def ray_goal(before, rule):
    a, b = before
    u, v = 1.0, 1.0
    if rule:
        if rule[0] != "gather" or rule[1] not in (0, 1) or rule[2] < 1.1:
            raise ValueError("Invalid ray")
        if rule[1] == 0:
            u = rule[2]
        else:
            v = rule[2]
    k = (a * u + b * v) / (u * u + v * v)
    return [k * u, k * v]


def change(a, b):
    if a == b:
        return "same"
    if not a or not b:
        return "presence"
    return "direction" if a[1] != b[1] else "amount"


def check(lengths, op, side):
    a, b = lengths
    if side:
        a, b = b, a
    return seam_line_residual(op[0], a, b, op[3] if len(op) > 3 else None) <= 3.0


def analyze(base, outline, old, new):
    block = base["drawings"][base["owners"]["joint"]]
    orig = block["entries"]["separate"]
    obj = orig["drawing"]["geometry"]
    idx = {pair(*s[:2]): j for j, s in enumerate(obj["stitches"])}
    truth = outline["proof"]["free"]
    z = old["scores"]["free"]
    ops = truth["ops"]
    if (
        len(ops) != z["matched"]
        or len(idx) != len(obj["stitches"])
        or len(idx) != z["requests"]
    ):
        raise ValueError("Broken addresses")
    before = block["free"]["before"]
    options = lattice(before)
    selected = [idx[pair(*op[1:3])] for op in ops]
    if len(set(selected)) != len(ops) or set(selected) != {
        l["stitch"] for l in truth["correspondence"] if l["source"] == "gt_match"
    }:
        raise ValueError("Transfer differs")
    side = [
        int(tuple(obj["stitches"][j][0]) != tuple(op[1]))
        for j, op in zip(selected, ops, strict=True)
    ]

    def commands(k):
        return new["entries"][new["owners"][k]]["rules"]

    labels = []
    for j, op, flip in zip(selected, ops, side, strict=True):
        a, b = commands("declared")[j], commands("median")[j]
        labels.append(
            {
                "index": j,
                "kind": op[0],
                "possible": int(any(check(v, op, flip) for v in options[j])),
                "difference": change(a, b),
            }
        )
    results = {}
    for k, entry in new["entries"].items():
        d = entry["closed"]
        if d["before"] != before:
            raise ValueError("Different incoming lengths")
        expected = [ray_goal(v, t) for v, t in zip(before, entry["rules"], strict=True)]
        if not np.allclose(expected, d["goal"], atol=0.0003, rtol=1e-6):
            raise ValueError("Changed ray projection")
        if d["drawing"]["status"] != "ok" or entry["solution"]["status"] != "ok":
            results[k] = {name: [] for name in STAGES}
            continue
        panel = d["drawing"]["geometry"]
        if panel["stitches"] != obj["stitches"]:
            raise ValueError("Reordered stitches")
        p = parse_output(compact(panel), "geometry")[0]
        q = restore(p, **entry["solution"]["step"])
        states = {
            "ideal": [
                i
                for i, (j, op, s) in enumerate(zip(selected, ops, side, strict=True))
                if check(d["goal"][j], op, s)
            ]
        }
        for name, shape in (("closed", p), ("final", q)):
            states[name] = [i for i, op in enumerate(ops) if residual(shape, op) <= 3.0]
        if k == "free" and (
            len(ops) - len(states["final"]) != z["over"]
            or set(range(len(ops))) - set(states["closed"]) != set(truth["bad"])
            or entry["solution"] != orig["solution"]
            or d["drawing"] != orig["drawing"]
        ):
            raise ValueError("Free replay failed")
        results[k] = states
    return {
        "labels": labels,
        "complete": z["complete"],
        "requested": len(idx),
        "targets": z["seams"],
        "arms": {k: results[new["owners"][k]] for k in ARMS},
    }


def subset(labels, tag):
    return {
        i
        for i, l in enumerate(labels)
        if tag == "all"
        or l["kind"] == tag
        or l["difference"] == tag
        or (tag == "changed" and l["difference"] != "same")
    }


def tables(rows):
    summaries = []
    contrasts = []
    for tag in STRATA:
        ix = [subset(r["labels"], tag) for r in rows]
        n = sum(map(bool, ix))
        total = sum(map(len, ix))
        possible = sum(
            r["labels"][i]["possible"]
            for r, ids in zip(rows, ix, strict=True)
            for i in ids
        )
        trace = {
            k: {
                s: [set(r["arms"][k][s]) & sel for r, sel in zip(rows, ix, strict=True)]
                for s in STAGES
            }
            for k in ARMS
        }
        for k in ARMS:
            for i, s in enumerate(STAGES):
                cells = trace[k][s]
                prev = trace[k][STAGES[max(i - 1, 0)]]
                summaries.append(
                    {
                        "support": tag,
                        "method": k,
                        "stage": s,
                        "designs": n,
                        "matched": total,
                        "covered": possible,
                        "passed": sum(map(len, cells)),
                        "gain": sum(
                            len(a - b) for a, b in zip(cells, prev, strict=True)
                        ),
                        "loss": sum(
                            len(b - a) for a, b in zip(cells, prev, strict=True)
                        ),
                    }
                )
        for k in CONTRAST:
            for s in STAGES:
                pairs = list(zip(trace["declared"][s], trace[k][s], strict=True))
                contrasts.append(
                    {
                        "support": tag,
                        "control": k,
                        "stage": s,
                        "matched": total,
                        "gain": sum(len(a - b) for a, b in pairs),
                        "loss": sum(len(b - a) for a, b in pairs),
                        "both": sum(len(a & b) for a, b in pairs),
                        "design_gain": sum(len(a) > len(b) for a, b in pairs),
                        "design_loss": sum(len(a) < len(b) for a, b in pairs),
                    }
                )
    all_rows = []
    for k in ARMS:
        for stage in STAGES:
            all_rows.append(
                {
                    "method": k,
                    "stage": stage,
                    "n": len(rows),
                    "generated": sum(r["requested"] for r in rows),
                    "targets": sum(r["targets"] for r in rows),
                    "matched": sum(len(r["labels"]) for r in rows),
                    "complete": sum(r["complete"] for r in rows),
                    "full": sum(
                        r["complete"] and len(r["arms"][k][stage]) == len(r["labels"])
                        for r in rows
                    ),
                }
            )
    return {
        "mstage_lengths.csv": summaries,
        "mstage_pairs.csv": contrasts,
        "mstage_designs.csv": all_rows,
    }


def run(root, first, published):
    private(root)
    files = {k: inputs(root / k, "all", script)[1] for k, script in SOURCES.items()}
    out = root / "material_stages"
    plan = {
        "code": digest(Path(__file__)),
        "plan": digest(Path("docs/material-stages.md")),
        "origin": {k: digest(root / k / "all/done.json") for k in SOURCES},
        "helpers": signature(
            (
                "train_material_choice",
                "draw_material_choice",
                "repair_rectangular_panels",
                "free_boundary_lengths",
                "minimum_seam_radius",
                "shared_lengths",
                "guard_cut_geometry",
                "score_coupled_images",
                "solve_local_seam_graph",
            )
        ),
    }
    if published:
        source, archive = inputs(out, "all", "material_stages")
        if source != plan:
            raise ValueError("Different inputs")
    else:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", plan)
    stamp = digest(out / "protocol.json")
    pilot = None if first else sealed(out, "first")
    rows = []
    saved = {}
    for i in PILOT if first else range(1, 501):
        f = f"case_{i:03d}.json"
        src = {k: checked(root / k, v, i) for k, v in files.items()}
        prev = src["curve_grade"]
        if (
            prev["input"]["draw"] != files["draw"][f]
            or prev["input"]["grade_outlines"] != files["grade_outlines"][f]
            or src["material_draw"]["input"] != files["draw"][f]
        ):
            raise ValueError("Wrong source files")
        row = json.loads(
            compact(
                {
                    "rank": i,
                    "source": stamp,
                    "input": {k: files[k][f] for k in files},
                    **analyze(*(src[k] for k in SOURCES)),
                }
            )
        )
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        if published:
            if checked(out, archive, i) != row:
                raise ValueError("Witness drift")
        else:
            record_json(out / f, row)
        saved[f] = digest(out / f)
        rows.append(row)
    part = "first" if first else "all"
    rep = tables(rows)
    if not published:
        finish(out, part, saved.copy(), rep)
    for name, data in rep.items():
        path = out / part / name
        if path.read_bytes() != render(data) or (
            published and path.read_bytes() != Path("reports", name).read_bytes()
        ):
            raise ValueError("Table drift")
        saved[part + "/" + name] = digest(path)
        print(name, digest(path))
    if saved != sealed(out, part):
        raise ValueError("Wrong manifest")
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(ap.parse_args()))
