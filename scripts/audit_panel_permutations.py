"""Check independent matching stability under relabelling at fixed panel costs."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from match_witness import BUDGET, EPS, assign, blocks, matrices, minimum, total
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_live_address import cohorts
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import decoded

from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact

REPEATS = 16


def alternatives(cost, i):
    rng = np.random.default_rng(1212 + i)
    base = assign(cost)
    optimum = total(cost, base)
    yield base
    for _ in range(REPEATS):
        left, right = [rng.permutation(n) for n in cost.shape]
        pairs = assign(cost[np.ix_(left, right)])
        perm = tuple(sorted((int(left[a]), int(right[b])) for a, b in pairs))
        if abs(total(cost, perm) - optimum) > EPS:
            raise ValueError("Changed matching objective")
        yield perm


def inspect(p, q, gt, truth, i):
    pn, gn, c, _ = matrices(p, gt)
    if len(pn) != len(gn) or len(p.stitches) != len(gt.stitches):
        raise ValueError("Not an exact graph")
    maps = list(alternatives(c, i))
    base = maps[0]
    parts = blocks(decoded(p), decoded(gt))
    optimum, witness = minimum(parts, pn, gn, c)
    witness = tuple((int(a), int(b)) for a, b in witness)
    diff = optimum - total(c, base)
    if diff < -EPS:
        raise ValueError("Invalid minimum")
    cache = {}

    def score(m):
        m = tuple((int(a), int(b)) for a, b in m)
        if m not in cache:
            data = {"pairs": [(pn[a], gn[b], float(c[a, b])) for a, b in m]}
            graph, info = intent_transfer(p, gt, truth, matching=data)
            ops = matched_ops(graph)
            if info["n_gt_match"] != len(ops) or info["n_declared"]:
                raise ValueError("Non-independent evaluation")
            ok = int(len(ops) == len(gt.stitches) > 0)
            clean = int(ok and all(residual(q, o) <= 3 for o in ops))
            cache[m] = {"matched": len(ops), "complete": ok, "directed": clean}
        return cache[m]

    v = [score(t) for t in maps]
    w = score(witness)
    summary = {
        "n_maps": len(set(maps)),
        "multiple": int(len(set(maps)) > 1),
        "seams": len(gt.stitches),
        "gap_um": round(1000 * max(diff, 0)),
        "tied": int(diff <= EPS),
        "near": int(diff <= BUDGET + EPS),
    }
    for k, b in v[0].items():
        values = [r[k] for r in v]
        summary.update(
            {
                k: b,
                "min_" + k: min(values),
                "max_" + k: max(values),
                "var_" + k: int(min(values) != max(values)),
                "witness_" + k: w[k],
            }
        )
    summary["incomplete_tied"] = int(not v[0]["complete"] and diff <= EPS)
    summary["incomplete_near"] = int(not v[0]["complete"] and diff <= BUDGET + EPS)
    return {
        "summary": summary,
        "maps": [[[int(a), int(b)] for a, b in m] for m in maps],
        "scores": v,
        "witness": [list(v) for v in witness],
    }


def run(paired, refs, draw, grade, out, first):
    _, dh = inputs(draw, "all", "draw_signed_feed")
    m, gh = inputs(grade, "all", "grade_signed_feed")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or m["inputs"][0] != digest(draw / "protocol.json")
        or m["refs"] != digest(refs)
    ):
        raise ValueError("Different split")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "grade_signed_feed",
                    "draw_signed_feed",
                    "match_witness",
                    "stitch_topology",
                    "score_coupled_images",
                    "score_stitch_program",
                    "free_boundary_lengths",
                    "score_live_address",
                    "solve_local_seam_graph",
                )
            ),
            "modules": {
                k: digest(Path("sewable/eval") / k)
                for k in ("metrics.py", "sewability.py")
            },
            "inputs": [digest(p / "all/done.json") for p in (draw, grade)],
            "refs": digest(refs),
            "repeats": REPEATS,
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    count = 0
    for i, ref in enumerate(cohort(paired, refs), 1):
        name = f"case_{i:03d}.json"
        g = checked(grade, gh, i)
        if g["input"][0] != dh[name]:
            raise ValueError("Different case")
        row = {
            "rank": i,
            "source": stamp,
            "input": [dh[name], gh[name]],
            **{k: g[k] for k in ("population", "unseen", "novel")},
        }
        if g["exact"]["plain"]:
            d = checked(draw, dh, i)["paths"]["plain"]
            e = d["entries"][d["owners"]["separate"]]
            p = parse_output(compact(e["drawing"]["geometry"]), "geometry")[0]
            q = restore(p, **e["solution"]["step"])
            gt, truth = reference(ref)
            row["reference"] = inspect(gt, gt, gt, truth, i)
            row["separate"] = inspect(p, q, gt, truth, i)
            initial = row["separate"]["summary"]
            if any(
                initial[k] != g["scores"]["plain"]["separate"][k]
                for k in ("complete", "matched", "directed")
            ):
                raise ValueError("Original verdict changed")
            count += 1
            if count % 25 == 0:
                print(count, flush=True)
        record_json(out / name, row)
        files[name] = digest(out / name)
        rows.append(row)
        if first and count == 8:
            break
    if count != (8 if first else 183):
        raise ValueError("Incomplete exact cohort")
    table = []
    for tag, v in [("pilot", rows)] if first else cohorts(rows):
        for m in ("reference", "separate"):
            a = [r[m]["summary"] for r in v if m in r]
            if not a:
                continue
            table.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(v),
                    "eligible": len(a),
                    **{k: sum(r[k] for r in a) for k in a[0]},
                }
            )
    finish(out, "first" if first else "all", files, {"permutations.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
