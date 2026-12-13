"""Distinguish impossible local reference, shared endpoint and amount failures."""

import argparse
from pathlib import Path

from amount_intersection import overlap
from check_run_transfer import same_role
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from minimum_seam_radius import individual, isolated
from predict_stitch_program import digest, record_json
from score_live_address import cohorts
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.core.geometry import Line
from sewable.gen.stitch_program import compact


def inspect(p, ops, x, g, method):
    pred = {pair(*o[1:3]): o for o in x["entries"][x["owners"][method]]["ops"]}
    moving, fixed = isolated(p, ops) if ops else ([], [])
    var = [i for i, o in enumerate(ops) if o[0] == "gather" and abs(o[3] - 1.1) > 1e-6]
    z = {"matched_variable": len(var)}
    for key in ("all", "variable"):
        indices = set(var if key == "variable" else range(len(ops)))
        first = indices.intersection(moving)
        second = indices.intersection(fixed)
        both_lines = sum(
            all(isinstance(p.edge(tuple(k)), Line) for k in ops[j][1:3]) for j in first
        )
        complete = bool(g["bounds"])
        radius = g["bounds"].get(key)
        joint = complete and radius is not None and radius <= 10 + 1e-7
        if joint and second:
            raise ValueError("False lower bound")
        for field, value in (
            ("chord_pairs", len(first)),
            ("line_pairs", both_lines),
            ("fixed_pairs", len(second)),
            ("complete", complete),
            ("chord", complete and bool(first)),
            ("lines", complete and bool(both_lines)),
            ("direction", complete and not first and bool(second)),
            ("shared", complete and not second and not joint),
            ("feasible", joint),
        ):
            z[key + "_" + field] = int(value)
    z.update(
        dict.fromkeys(
            (
                "roles",
                "impossible",
                "short",
                "pred_only_fail",
                "incompatible",
                "compatible",
                "any_incompatible",
                "compatible_complete",
                "complete_wrong_donor",
            ),
            0,
        )
    )
    details = []
    for i in var:
        o = ops[i]
        a, b = map(tuple, o[1:3])
        op = pred[pair(a, b)]
        if not same_role(op, o):
            z["complete_wrong_donor"] = int(bool(g["bounds"]))
            continue
        z["roles"] += 1
        d = individual(p.edge(a), 10.0)[1]
        r = individual(p.edge(b), 10.0)[1]
        possible = overlap(d, r, [o[3]])
        if possible != (i not in fixed):
            raise ValueError("Inconsistent interval")
        if not possible:
            field = "impossible"
            z["short"] += int(d[1] / o[3] < r[0] - 3.0)
        elif not overlap(d, r, [op[3]]):
            field = "pred_only_fail"
        elif not overlap(d, r, [op[3], o[3]]):
            field = "incompatible"
        else:
            field = "compatible"
        z[field] += 1
        details.append([i, field])
    z["any_incompatible"] = int(z["incompatible"] + z["pred_only_fail"] > 0)
    z["compatible_complete"] = int(z["all_feasible"] and z["compatible"] == len(var))
    return z, details


def run(vec, base, projection, grade, out, first):
    roots = (vec, base, projection, grade)
    names = (
        "draw_panel_vectors",
        "grade_panel_vectors",
        "project_amount_exchange",
        "grade_amount_exchange",
    )
    meta, locks = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[3]["inputs"][:2] != hashes[:2]
        or meta[3]["inputs"][-1] != hashes[2]
    ):
        raise ValueError("Changed grade")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[3]["helpers"],
                **signature(
                    (*names, "minimum_seam_radius", "seam_reach", "amount_intersection")
                ),
            },
            "inputs": hashes,
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        v, b, x, g = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if g["input"][:2] != hh[:2] or g["input"][-1] != hh[2]:
            raise ValueError("Wrong case")
        d = v["drafts"]["free"]["drawing"]
        p = (
            parse_output(compact(d["geometry"]), "geometry")[0]
            if d["status"] == "ok"
            else None
        )
        ops = b["proof"]["free"]["initial"]["ops"] if p else []
        row = {
            "rank": i,
            "input": hh,
            "source": stamp,
            **{k: g[k] for k in ("population", "unseen", "novel")},
        }
        for m in ("own", "median"):
            row[m], row[m + "_proof"] = inspect(p, ops, x, g, m)
            if row[m]["roles"] != g["scores"]["own"]["roles"]:
                raise ValueError("Changed roles")
        record_json(out / f, row)
        files[f] = digest(out / f)
        rows.append(row)
    table = []
    for tag, group in [("pilot", rows)] if first else cohorts(rows):
        for m in ("own", "median"):
            table.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(group),
                    **{k: sum(z[m][k] for z in group) for k in group[0][m]},
                }
            )
    finish(out, "first" if first else "all", files, {"geometry.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("vec", "base", "projection", "grade", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
