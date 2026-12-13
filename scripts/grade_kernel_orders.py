"""Grade entire drawings when the new reranker chooses all actions or just sewn order."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_kernel_orders import MODES
from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RULES, evaluate
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_live_address import cohorts
from score_panel_paths import measure
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact


def compare(ref, d, s, b):
    values = {"base": b["scores"]["native_merged"]}
    proof = {}
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    for m, z in d["entries"].items():
        result, trace = evaluate(
            ref,
            target,
            reference(ref),
            {"drawing": z["drawing"], "solutions": dict.fromkeys(RULES, z["solution"])},
            s["values"][m]["exact"],
        )
        values[m] = result["program"]
        proof[m] = trace
    scores = {}
    for m in ("base", *MODES):
        owner = d["owners"].get(m, m)
        rec = s["values"][m]
        if (
            int(owner != "base") != rec["changed"]
            or rec["exact"] != s["values"][owner]["exact"]
        ):
            raise ValueError("Different selection")
        scores[m] = {
            **{k: values[owner][k] for k in FIELDS},
            **{k: rec[k] for k in ("exact", "oriented", "changed")},
        }
    return scores, proof


def report(rows, first):
    table = []
    for tag, g in [("pilot", rows)] if first else cohorts(rows):
        for m in ("base", *MODES):
            seq = [r["scores"][m] for r in g]
            z = aggregate(seq, FIELDS + ("exact", "oriented", "changed"))
            for k in (
                "exact",
                "oriented",
                "complete",
                "t2",
                "verified",
                "exact_verified",
            ):
                delta = [r["scores"][m][k] - r["scores"]["base"][k] for r in g]
                z["gain_" + k] = delta.count(1)
                z["loss_" + k] = delta.count(-1)
            table.append({"support": tag, "n": len(g), "method": m, **z})
    return {"geometry.csv": table}


def worker(task):
    path, row, ref, d, b = task
    target = measure(structure(json.loads(ref["geometry_text"])))
    metrics = {}
    for m, t in d["actions"].items():
        desc = measure(shape(t))
        metrics[m] = {k: int(desc[k] == target[k]) for k in ("exact", "oriented")}
        metrics[m]["changed"] = int(d["picks"][m] != 0)
        if m != "order" and any(
            metrics[m][k] != row["expected"][m][k] for k in ("exact", "oriented")
        ):
            raise ValueError("Changed graph score")
    if metrics["order"]["oriented"] != metrics["hybrid"]["oriented"]:
        raise ValueError("Changed order")
    scores, proof = compare(ref, d, {"values": metrics}, b)
    row["scores"] = scores
    record_json(path, json.loads(compact({**row, "proof": proof})))
    return path.name, digest(path), row


def run(paired, refs, draw, score, baseline, out, first, workers):
    roots = [draw, score, baseline]
    names = ("draw_kernel_orders", "score_graph_kernel", "grade_fragment_votes")
    meta, h = zip(
        *(inputs(p, "all", m) for p, m in zip(roots, names, strict=True)), strict=True
    )
    pilot = inputs(draw, "first", "draw_kernel_orders")[1]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not meta[1]["refs"] == meta[2]["refs"] == digest(refs)
        or [meta[1]["inputs"][k] for k in (0, 1, 2, 4)] != meta[0]["inputs"]
        or len(pilot) != 8
        or any(v != h[0][k] for k, v in pilot.items())
    ):
        raise ValueError("Mixed sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    *names,
                    "grade_port_stream",
                    "score_panel_paths",
                    "score_anonymous_beam",
                    "audit_sewn_order",
                    "stitch_topology",
                    "score_live_address",
                    "score_stitch_program",
                    "run_free_boundary",
                    "grade_direct_control",
                )
            ),
            "refs": digest(refs),
            "inputs": [digest(p / "all/done.json") for p in roots],
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    tasks = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        d, s, b = [checked(p, hh, i) for p, hh in zip(roots, h, strict=True)]
        if (
            d["input"] != [s["input"][j] for j in (0, 1, 2, 4)]
            or b["input"][0] != s["input"][2]
            or d["picks"]["hybrid"] != s["picks"]["hybrid_old"]
        ):
            raise ValueError("Different case")

        row = {
            "rank": i,
            "source": stamp,
            "input": [hh[f] for hh in h],
            "expected": {
                "base": s["values"]["native_old"],
                "hybrid": s["values"]["hybrid_old"],
            },
            **{k: b[k] for k in ("population", "unseen", "novel")},
        }
        tasks.append((out / f, row, ref, d, b))
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for name, hsh, record in executor.map(worker, tasks):
            files[name] = hsh
            rows.append(record)
            if len(rows) % 50 == 0:
                print(len(rows), flush=True)
    finish(out, "first" if first else "all", files, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "score", "baseline", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    run(**vars(ap.parse_args()))
