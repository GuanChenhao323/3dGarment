"""Bound complete and directed agreement without changing an optimal panel assignment cost."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from match_witness import EPS, matrices
from optimal_panel_maps import Family
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_live_address import cohorts
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact

METHODS = ("reference", "equal", "separate")
TESTS = ("complete", "directed")


def certify(p, q, gt, truth, prior):
    pn, gn, c, d = matrices(p, gt)
    f = Family(c)
    secondary = f.secondary(d)
    if f.cost(secondary) > f.limit or len(p.stitches) != len(gt.stitches):
        raise ValueError("Different scope")
    source = {pair(s.a, s.b): (pn.index(s.a[0]), pn.index(s.b[0])) for s in p.stitches}
    cache = {}

    def evaluate(perm):
        if perm not in cache:
            mapping = {
                "pairs": [(pn[i], gn[j], float(c[i, j])) for i, j in enumerate(perm)]
            }
            graph, info = intent_transfer(p, gt, truth, matching=mapping)
            ops = matched_ops(graph)
            links = {pair(*t[1:3]): t for t in ops}
            if (
                info["n_declared"]
                or len(links) != len(ops)
                or not links.keys() <= source.keys()
            ):
                raise ValueError("Invalid transfer")
            partial = next((v for k, v in source.items() if k not in links), ())
            bad = partial or next(
                (source[k] for k, t in links.items() if residual(q, t) > 3), ()
            )
            cache[perm] = {"complete": partial, "directed": bad}
        return cache[perm]

    inc = set(source.values())
    metrics = {
        "ambiguous": int(any(len(t) > 1 for t in f.allowed)),
        "changed": int(secondary != f.base),
    }
    proof = {"base": list(f.base), "placement": list(secondary)}
    for k in TESTS:

        def failure(v, key=k):
            return evaluate(v)[key]

        yes = f.success(failure)
        no = f.counterexample(inc, failure)
        base = int(not failure(f.base))
        placed = int(not failure(secondary))
        lo, hi = int(no is None), int(yes is not None)
        if not lo <= base <= hi or not lo <= placed <= hi or prior[k] != base:
            raise ValueError("Unreproduced decision")
        if prior.get("min_" + k, base) < lo or prior.get("max_" + k, base) > hi:
            raise ValueError("Missed permutation witness")
        metrics.update(
            {
                k: base,
                "lower_" + k: lo,
                "upper_" + k: hi,
                "variable_" + k: hi - lo,
                "placed_" + k: placed,
                "gain_" + k: int(placed > base),
                "loss_" + k: int(placed < base),
            }
        )
        proof[k] = {
            "pass": None if yes is None else list(yes),
            "fail": None if no is None else list(no),
        }
    return {"summary": metrics, "examples": proof}


def contrasts(cases):
    out = {}
    for k in TESTS:
        a, b = [cases[m]["summary"] for m in ("separate", "equal")]
        out["min_delta_" + k] = a["lower_" + k] - b["upper_" + k]
        out["max_delta_" + k] = a["upper_" + k] - b["lower_" + k]
        out["base_delta_" + k] = a[k] - b[k]
        out["placement_delta_" + k] = a["placed_" + k] - b["placed_" + k]
    return out


def run(paired, refs, draw, equal, score, audit, out, first):
    roots = [draw, equal, score, audit]
    names = (
        "draw_signed_feed",
        "draw_geometry_controls",
        "grade_geometry_controls",
        "audit_panel_permutations",
    )
    metas, h = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not metas[2]["refs"] == metas[3]["refs"] == digest(refs)
        or metas[3]["inputs"][0] != digest(draw / "all/done.json")
        or metas[1]["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Mixed inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **metas[3]["helpers"],
                **signature((*names, "optimal_panel_maps", "compare_visible_repairs")),
            },
            "modules": metas[3]["modules"],
            "inputs": [digest(p / "all/done.json") for p in roots],
            "eps": EPS,
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    n = 0
    for i, ref in enumerate(cohort(paired, refs), 1):
        name = f"case_{i:03d}.json"
        a = checked(audit, h[3], i)
        hashes = [v[name] for v in h]
        row = {
            "rank": i,
            "source": stamp,
            "input": hashes,
            **{k: a[k] for k in ("unseen", "novel", "population")},
        }
        if "reference" in a:
            s, z, g = [checked(p, v, i) for p, v in zip(roots[:3], h[:3], strict=True)]
            if (
                a["input"][0] != hashes[0]
                or g["input"][0] != hashes[1]
                or g["input"][3] != hashes[0]
            ):
                raise ValueError("Changed case")
            gt, truth = reference(ref)
            row["reference"] = certify(gt, gt, gt, truth, a["reference"]["summary"])
            block = s["paths"]["plain"]
            for m, e in (
                ("separate", block["entries"][block["owners"]["separate"]]),
                ("equal", z["entries"]["equal"]),
            ):
                p = parse_output(compact(e["drawing"]["geometry"]), "geometry")[0]
                q = restore(p, **e["solution"]["step"])
                old = a[m]["summary"] if m == "separate" else g["scores"][m]
                row[m] = certify(p, q, gt, truth, old)
                if any(row[m]["summary"][k] != g["scores"][m][k] for k in TESTS):
                    raise ValueError("Wrong decision")
            row["contrast"] = {"summary": contrasts(row)}
            n += 1
            if n % 20 == 0:
                print(n, flush=True)
        record_json(out / name, row)
        rows.append(row)
        files[name] = digest(out / name)
        if first and n == 8:
            break
    if n != (8 if first else 183):
        raise ValueError("Missing exact predictions")
    results = {"maps.csv": [], "bounds.csv": []}
    for tag, v in [("pilot", rows)] if first else cohorts(rows):
        for m in (*METHODS, "contrast"):
            a = [r[m]["summary"] for r in v if m in r]
            if a:
                key = "bounds.csv" if m == "contrast" else "maps.csv"
                results[key].append(
                    {
                        "support": tag,
                        "method": m,
                        "n": len(v),
                        "eligible": len(a),
                        **{k: sum(r[k] for r in a) for k in a[0]},
                    }
                )
    finish(out, "first" if first else "all", files, results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "equal", "score", "audit", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
