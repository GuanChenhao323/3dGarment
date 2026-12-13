"""Recompute graph coverage on the matched decoder and independently grade drawings."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_connected_comparison import MODES, NAMES, candidates, choose
from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RULES, evaluate
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_connected_panels import combine, report
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact

ROOTS = (*NAMES, "draw_connected_comparison", "score_connected_panels")


def rank(seq, draw, old, graph):
    actions, pools = candidates(*seq)
    scores = draw["scores"]
    if len(scores) != len(actions) or choose(actions, scores, pools) != draw["choices"]:
        raise ValueError("Changed ranking")
    exact, runs = contour_key(*graph), contour_key(*graph, True)
    rows = []
    for j, a in enumerate(actions):
        g = shape(a)
        rows.append(
            {
                "index": j,
                "score": scores[j][0],
                "valid": 1,
                "new": 0,
                "source": "pool",
                "exact": int(contour_key(*g) == exact),
                "runs": int(contour_key(*g, True) == runs),
                "count": int(len(g[1]) == len(graph[1])),
            }
        )
    n = len(pools["plain"])
    ids = {"plain": pools["plain"]}
    for k in ("serial", "connected"):
        ids[k] = pools[k][n:]
        ids["plain_" + k] = pools[k]
    results = {}
    for m, ind in ids.items():
        cur = combine([rows[j] for j in ind])
        prev = old["results"][m]
        if any(prev[k] != cur[k] for k in ("pool", "size")):
            raise ValueError("Changed candidate pool")
        cur["new"] = prev["new"]
        results[m] = cur
    return results, [r["exact"] for r in rows], exact


def grade(seq, ref):
    p, s, c, base, draw, old = seq
    results, flags, target = rank(
        (p, s, c), draw, old, structure(json.loads(ref["geometry_text"]))
    )
    truth = reference(ref)
    stats, proof = {}, {}
    for m in MODES:
        j = draw["choices"][m]
        owner = draw["owners"][m]
        exact = flags[j] if j is not None else 0
        if owner == m:
            e = draw["entries"][m]
            if m == "native_plain":
                orig = base["paths"]["plain"]
                if e != orig["entries"][orig["owners"]["separate"]]:
                    raise ValueError("Changed drawing")
            res, proof[m] = evaluate(
                ref,
                target,
                truth,
                {
                    "drawing": e["drawing"],
                    "solutions": dict.fromkeys(RULES, e["solution"]),
                },
                exact,
            )
            stats[m] = {"exact": exact, **{k: res["program"][k] for k in FIELDS}}
        else:
            stats[m] = stats[owner]
            if stats[m]["exact"] != exact:
                raise ValueError("Inconsistent reuse")
    return {
        **{k: old[k] for k in ("unseen", "novel_runs", "new", "reachable", "whole")},
        "results": results,
        "stats": stats,
        "proof": proof,
    }


def summary(rows):
    table = report(rows)
    closure = []
    changes = []
    for tag, key in (
        ("all", None),
        ("unseen", "unseen"),
        ("runs", "novel_runs"),
        ("output", "new"),
    ):
        group = [r["stats"] for r in rows if not key or r[key]]
        if not group:
            continue
        for m in MODES:
            head = {"support": tag, "method": m, "n": len(group)}
            closure.append(
                {**head, **aggregate([r[m] for r in group], ("exact", *FIELDS))}
            )
            for base in dict.fromkeys(["native_plain", m.split("_")[0] + "_plain"]):
                if base == m:
                    continue
                for k in ("exact", "complete", "verified", "exact_verified", "t2"):
                    delta = [r[m][k] - r[base][k] for r in group]
                    changes.append(
                        {
                            **head,
                            "base": base,
                            "metric": k,
                            "gain": delta.count(1),
                            "loss": delta.count(-1),
                            "delta": sum(delta),
                        }
                    )
    return {**table, "closure.csv": closure, "contrasts.csv": changes}


def run(paired, refs, roots, out, first):
    meta, locks = zip(
        *(inputs(d, "all", k) for d, k in zip(roots, ROOTS, strict=True)), strict=True
    )
    stamps = [digest(d / "protocol.json") for d in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[4]["paired"] != digest(paired / "paired.json")
        or meta[4]["inputs"] != stamps[:4]
        or meta[5]["refs"] != digest(refs)
        or [meta[5]["inputs"][j] for j in (0, 2, 3)] != stamps[:3]
    ):
        raise ValueError("Mixed sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "refs": digest(refs),
            "helpers": {
                **meta[4]["helpers"],
                **meta[5]["helpers"],
                **signature(
                    (
                        *ROOTS,
                        "grade_direct_control",
                        "grade_port_stream",
                        "score_stitch_program",
                        "score_stitch_vertex",
                        "run_free_boundary",
                    )
                ),
            },
            "inputs": [digest(d / "all/done.json") for d in roots],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "grade_connected_comparison")[1]
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        hh = [h[f] for h in locks]
        if not first and i <= 8:
            row = checked(out, pilot, i)
            if row["input"] != hh:
                raise ValueError("Changed pilot")
        else:
            seq = [checked(d, h, i) for d, h in zip(roots, locks, strict=True)]
            if (
                seq[4]["input"] != hh[:4]
                or [seq[5]["input"][j] for j in (0, 2, 3)] != hh[:3]
            ):
                raise ValueError("Wrong image")
            row = {"source": stamp, "input": hh, "rank": i, **grade(seq, ref)}
            record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        row.pop("proof")
        rows.append(row)
        if i <= 8 or i % 25 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, summary(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs"):
        ap.add_argument(k, type=Path)
    ap.add_argument("roots", type=Path, nargs=len(ROOTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
