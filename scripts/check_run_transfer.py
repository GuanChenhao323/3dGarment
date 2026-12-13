"""Independent numerical ratio check and transfer at frozen generated addresses."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from paired_runs import reduce_runs
from predict_stitch_program import digest, record_json
from project_common_start import ARMS
from score_coupled_images import cohort, displacement
from score_live_address import cohorts
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import decoded

from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import compact


def numerical_bounds(a, b, kind, reverse, r, floor):
    # At fixed x the smallest admissible lengths minimize the homogeneous residual.
    def ok(x):
        second = max(b * floor, a * floor / x)
        first = second * x
        u, v = (second, first) if reverse else (first, second)
        return seam_line_residual(kind, u, v, r) <= 3

    center = (1 / r if reverse else r) if kind == "gather" else 1.0
    if not ok(center) or ok(1e-10) or ok(1e10):
        raise ValueError("Invalid bracket")

    def boundary(bad):
        good = center
        for _ in range(85):
            mid = (good + bad) / 2
            if ok(mid):
                good = mid
            else:
                bad = mid
        return good

    return boundary(1e-10), boundary(1e10)


def certify(ref, record):
    p, g = reference(ref)
    rules = {}
    for c in g.constraints:
        if c.type in ("seam_equal", "ease", "gather"):
            a, b = c.args["a"], c.args["b"]
            rules[pair(a, b)] = (
                c.type,
                tuple(a) > tuple(b),
                c.args.get("r", c.args.get("r_max")),
            )
    critical = []
    for detail in record["proof"]:
        keys = [pair(*t) for t in detail["block"]]
        seq = [(p.edge(a).length(), p.edge(b).length(), *rules[a, b]) for a, b in keys]
        for percent in (100, 90, 80, 50):
            intervals = [numerical_bounds(*row, percent / 100) for row in seq]
            lo = max(x for x, _ in intervals)
            hi = min(y for _, y in intervals)
            if int(lo > hi + 1e-10) != detail["stats"][f"fail_{percent}"]:
                raise ValueError("Numerical feasibility differs")
            if (
                percent == 80
                and max(
                    abs(x - y) for x, y in zip(detail["bounds"], (lo, hi), strict=True)
                )
                > 1e-8
            ):
                raise ValueError("Different endpoints")
        if lo > hi + 1e-10:
            critical.append((keys, sorted(rules[k][0] for k in keys), lo - hi))
    return critical


def same_role(a, b):
    return a[0] == b[0] and (a[0] == "seam_equal" or tuple(a[1]) == tuple(b[1]))


def transfer(critical, v, b, z):
    d = v["drafts"]["free"]["drawing"]
    methods = ("raw", *ARMS)
    total = len(critical)
    basic = {
        "critical": total,
        "eligible": int(bool(total)),
        "plain_gather": sum(
            kinds == ["gather", "seam_equal"] for _, kinds, _ in critical
        ),
        "plain_ease": sum(kinds == ["ease", "seam_equal"] for _, kinds, _ in critical),
    }
    cols = (
        "matched",
        "adjacent",
        "roles",
        "solved",
        "adjacent_solved",
        "roles_solved",
        "solved_design",
        "all_solved",
        "solved_parts",
        "matched_parts",
    )
    result = {m: {**basic, **dict.fromkeys(cols, 0)} for m in methods}
    if not total or d["status"] != "ok":
        return result, []
    trace = b["proof"]["free"]["initial"]
    p = parse_output(compact(d["geometry"]), "geometry")[0]
    data = decoded(p)
    if any(
        (s.a, s.b) != (u, w) for s, (u, w, _) in zip(p.stitches, data[1], strict=True)
    ):
        raise ValueError("Noncanonical endpoints")
    groups = {key: i for i, group in enumerate(reduce_runs(data)[1]) for key in group}
    mapping = {}
    truth = {pair(*t[1:3]): t for t in trace["ops"]}
    for s, rec in zip(p.stitches, trace["correspondence"], strict=True):
        if rec["source"] != "gt_match":
            continue
        gt = pair(*rec["gt"])
        k = pair(s.a, s.b)
        if gt in mapping or k not in truth or rec["type"] != truth[k][0]:
            raise ValueError("Non-injective mapping")
        mapping[gt] = k
    proof = []
    for m in methods:
        if m == "raw":
            q = p
            pred = {}
        else:
            e = z["entries"][z["owners"][m]]
            pred = {pair(*o[1:3]): o for o in e["ops"]}
            q = (
                restore(p, **e["solution"]["step"])
                if e["solution"]["status"] == "ok"
                else None
            )
        if q is not None and displacement(p, q) > 10.00001:
            raise ValueError("Out of budget")
        rec = result[m]
        for keys, _, gap in critical:
            mapped = [mapping[k] for k in keys if k in mapping]
            full = len(mapped) == len(keys)
            adjacent = full and len({groups[k] for k in mapped}) == 1
            correct = (
                m != "raw"
                and full
                and all(same_role(pred[k], truth[k]) for k in mapped)
            )
            errors = [residual(q, truth[k]) for k in mapped] if q is not None else []
            solved = full and q is not None and all(err <= 3.0 for err in errors)
            rec["matched"] += int(full)
            rec["matched_parts"] += len(mapped)
            rec["adjacent"] += int(adjacent)
            rec["roles"] += int(correct)
            rec["solved"] += int(solved)
            rec["solved_parts"] += sum(err <= 3.0 for err in errors)
            rec["adjacent_solved"] += int(adjacent and solved)
            rec["roles_solved"] += int(correct and solved)
            proof.append(
                {
                    "method": m,
                    "keys": keys,
                    "mapped": mapped,
                    "gap": gap,
                    "errors": errors,
                    "adjacent": adjacent,
                    "correct": correct,
                }
            )
        rec["all_solved"] = int(total == rec["solved"])
        rec["solved_design"] = int(rec["solved"] > 0)
    return result, proof


def run(paired, refs, bounds, vec, base, project, out, first):
    roots = [bounds, vec, base, project]
    names = (
        "audit_run_ratios",
        "draw_panel_vectors",
        "grade_panel_vectors",
        "project_common_start",
    )
    meta, locks = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not meta[0]["paired"] == meta[3]["paired"] == digest(paired / "paired.json")
        or not meta[0]["refs"] == meta[2]["refs"] == digest(refs)
        or meta[3]["inputs"][0] != digest(vec / "all/done.json")
    ):
        raise ValueError("Incorrect inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[0]["helpers"],
                **meta[3]["helpers"],
                **signature(
                    (
                        *names,
                        "score_stitch_program",
                        "solve_local_seam_graph",
                        "score_coupled_images",
                    )
                ),
            },
            "inputs": [digest(p / "all/done.json") for p in roots],
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        t, v, b, z = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hashes = [h[f] for h in locks]
        if not b["input"] == z["input"][0] == hashes[1] or b["unseen"] != t["unseen"]:
            raise ValueError("Inconsistent anchor")
        targets = certify(ref, t)
        values, proof = transfer(targets, v, b, z)
        row = {
            "rank": i,
            "source": stamp,
            "input": hashes,
            "values": values,
            **{k: t[k] for k in ("population", "unseen", "novel")},
        }
        record_json(out / f, json.loads(compact({**row, "proof": proof})))
        files[f] = digest(out / f)
        rows.append(row)
    if len(rows) != (8 if first else 500):
        raise ValueError("Missing designs")
    table = []
    for tag, group in [("pilot", rows)] if first else cohorts(rows):
        for m, fields in rows[0]["values"].items():
            table.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(group),
                    **{k: sum(r["values"][m][k] for r in group) for k in fields},
                }
            )
    finish(out, "first" if first else "all", files, {"transfer.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "bounds", "vec", "base", "project", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
