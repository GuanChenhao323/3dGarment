"""Check selected masked replacements on all paired development images."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_connected_comparison import candidates, choose
from draw_port_stream import checked
from draw_screened_panels import NAMES, rename, stage
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RULES, evaluate
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact

ROOTS = (
    *NAMES,
    "draw_screened_panels",
    "score_screened_panels",
    "draw_connected_comparison",
    "grade_connected_comparison",
)
MODES = ("plain", "novel", "mask")


def ranks(scores, indices, hits):
    ordered = sorted(indices, key=lambda j: -scores[j][0])
    return {
        k: int(any(j in hits for j in ordered[:n]))
        for k, n in (("first", 1), ("eight", 8), ("pool", len(ordered)))
    }


def check_selection(seq, ref):
    p, b, c, base, draw, screen, previous, old = seq
    actions, pools = candidates(*stage((p, b, c, base))[:3])
    scores = draw["scores"]
    if (
        len(actions) != len(scores)
        or {rename(k): v for k, v in choose(actions, scores, pools).items()}
        != draw["choices"]
    ):
        raise ValueError("Selection differs")
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    n = len(pools["plain"])
    hits = {j for j in range(n) if contour_key(*shape(actions[j])) == target}
    if scores[:n] != previous["scores"][:n] or bool(hits) != bool(
        screen["results"]["plain"]["exact"]
    ):
        raise ValueError("Plain baseline drift")
    indices = {
        "plain": pools["plain"],
        "novel": pools["serial"],
        "mask": pools["connected"],
    }
    for k in MODES[1:]:
        ids = indices[k][n:]
        if len(ids) != screen["results"][k]["size"]:
            raise ValueError("Changed proposal budget")
        for position in screen["results"][k]["hits"]:
            j = ids[position]
            if contour_key(*shape(actions[j])) != target:
                raise ValueError("Wrong shortlist match")
            hits.add(j)
    rank = {k: ranks(scores, ids, hits) for k, ids in indices.items()}
    details = {}
    stats = {}
    reused = {}
    for m, e in previous["entries"].items():
        reused[compact(e)] = old["stats"][m]
    for m, e in draw["entries"].items():
        if compact(e) in reused:
            stats[m] = reused[compact(e)]
            details[m] = {"reused": True}
        else:
            exact = int(draw["choices"][m] in hits)
            result, trace = evaluate(
                ref,
                target,
                reference(ref),
                {
                    "drawing": e["drawing"],
                    "solutions": dict.fromkeys(RULES, e["solution"]),
                },
                exact,
            )
            stats[m] = {"exact": exact, **{k: result["program"][k] for k in FIELDS}}
            details[m] = trace
    graded = {}
    for m, owner in draw["owners"].items():
        k = m.split("_")[1]
        z = stats[owner]
        if z["exact"] != int(draw["choices"][m] in hits):
            raise ValueError("Wrong graph")
        if m.startswith("native_") and z["exact"] != rank[k]["first"]:
            raise ValueError("Wrong first")
        if k == "plain" and z != old["stats"][m]:
            raise ValueError("Original selection changed")
        if z["exact"] > rank[k]["pool"]:
            raise ValueError("Unavailable graph")
        a = m.split("_")[0] + "_plain"
        graded[m] = {**z, "changed": int(owner != draw["owners"][a])}
    return {
        "graded": graded,
        "ranking": rank,
        "detail": details,
        "unseen": old["unseen"],
        "novel_runs": old["novel_runs"],
    }


def report(rows):
    proposals = []
    closure = []
    moves = []
    for tag, key in (("all", None), ("unseen", "unseen"), ("runs", "novel_runs")):
        group = [r for r in rows if not key or r[key]]
        if not group:
            continue
        for m in MODES:
            proposals.append(
                {
                    "support": tag,
                    "method": m,
                    "n": len(group),
                    **{
                        k: sum(r["ranking"][m][k] for r in group)
                        for k in ("first", "eight", "pool")
                    },
                }
            )
        for m in group[0]["graded"]:
            z = [r["graded"] for r in group]
            head = {"support": tag, "method": m, "n": len(group)}
            closure.append(
                {**head, **aggregate([v[m] for v in z], ("changed", "exact", *FIELDS))}
            )
            base = m.split("_")[0] + "_plain"
            if base != m:
                for k in ("exact", "complete", "t2", "verified", "exact_verified"):
                    diff = [v[m][k] - v[base][k] for v in z]
                    moves.append(
                        {
                            **head,
                            "base": base,
                            "metric": k,
                            "gain": diff.count(1),
                            "loss": diff.count(-1),
                            "delta": sum(diff),
                        }
                    )
    return {"proposals.csv": proposals, "closure.csv": closure, "moves.csv": moves}


def run(paired, refs, roots, out, first):
    meta, locks = zip(
        *(
            inputs(p, "first" if first and j == 4 else "all", m)
            for j, (p, m) in enumerate(zip(roots, ROOTS, strict=True))
        ),
        strict=True,
    )
    stamps = [digest(p / "protocol.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[4]["paired"] != digest(paired / "paired.json")
        or meta[4]["inputs"] != stamps[:4]
        or meta[4]["models"] != meta[6]["models"]
        or meta[5]["inputs"][-1] != stamps[2]
        or meta[7]["inputs"][4] != digest(roots[6] / "all/done.json")
        or not meta[5]["refs"] == meta[7]["refs"] == digest(refs)
    ):
        raise ValueError("Different sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "refs": digest(refs),
            "helpers": {**meta[4]["helpers"], **meta[7]["helpers"], **signature(ROOTS)},
            "inputs": stamps,
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "grade_screened_panels")[1]
    files = {}
    rows = []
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
                or seq[5]["input"][2] != hh[2]
                or seq[7]["input"][4] != hh[6]
                or [seq[6]["input"][j] for j in (0, 2, 3)] != [hh[j] for j in (0, 1, 3)]
                or seq[5]["unseen"] != seq[7]["unseen"]
            ):
                raise ValueError("Wrong image")
            row = {"rank": i, "source": stamp, "input": hh, **check_selection(seq, ref)}
            record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        row.pop("detail")
        rows.append(row)
        if i <= 8 or i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs"):
        ap.add_argument(k, type=Path)
    ap.add_argument("roots", type=Path, nargs=len(ROOTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
