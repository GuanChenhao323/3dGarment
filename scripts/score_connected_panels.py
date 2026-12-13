"""Grade graph coverage, ranking and training support on paired image inputs."""

import argparse
import json
from pathlib import Path

from audit_connected_capacity import Inventory
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from index_connected_panels import catalog, decode_tables
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from seam_fragments import signature
from stitch_topology import contour_key, structure

NAMES = (
    "predict_completed_pairs",
    "audit_generated_connectivity",
    "predict_panel_splices",
    "propose_connected_panels",
    "audit_connected_capacity",
)
FIELDS = ("valid", "exact", "runs", "count")
METHODS = ("plain", "serial", "connected", "plain_serial", "plain_connected")


def library_keys(db):
    tables = decode_tables(db)
    return {tuple(tables[i] for i in row) for row in db["train"]}


def sublibrary(db, ids):
    subset = [db["train"][i] for i in ids]
    keys = sorted({k for row in subset for k in row})
    remap = {k: j for j, k in enumerate(keys)}
    return Inventory(
        {
            "components": [db["components"][j] for j in keys],
            "cuts": [db["cuts"][j] for j in keys],
            "train": [[remap[k] for k in row] for row in subset],
        }
    )


def grade(seq, truth, known, method):
    rows = []
    seen = set()
    for i, z in enumerate(seq):
        graph = shape(z["actions"])
        exact = contour_key(*graph)
        if method == "connected" and exact in seen:
            raise ValueError("Graph duplication")
        seen.add(exact)
        rows.append(
            {
                "index": i,
                "source": method,
                "score": z["logp"] / len(z["actions"])
                if method == "plain"
                else z["score"],
                "exact": int(exact == truth[0]),
                "runs": int(contour_key(*graph, True) == truth[1]),
                "count": int(len(graph[1]) == truth[2]),
                "new": int(exact not in known),
                "valid": 1,
            }
        )
    return rows


def combine(rows):
    order = sorted(rows, key=lambda r: -r["score"])
    metrics = {
        "size": len(rows),
        "new": sum(r["new"] for r in rows),
        "first": order[:1],
    }
    for flag, k in (("best", 1), ("eight", 8), ("pool", len(rows))):
        metrics[flag] = {m: max((z[m] for z in order[:k]), default=0) for m in FIELDS}
    metrics["hits"] = [
        (z["source"], z["index"], j + 1) for j, z in enumerate(order) if z["exact"]
    ]
    return metrics


def assess(graph, seq, db, known):
    plain, conn, serial, gen, capacity = seq
    if (
        serial["retrieved"] != gen["retrieved"]
        or max(len(serial["beam"]), len(gen["beam"])) > 64
    ):
        raise ValueError("Different retrieval or budget")
    target = contour_key(*graph), contour_key(*graph, True), len(graph[1])
    if (target[0] in known) == bool(conn["unseen"]):
        raise ValueError("Changed training key")
    reach = sublibrary(db, gen["retrieved"]).assess(graph, "exact")
    if reach["width"] < capacity["exact"]["width"]:
        raise ValueError("More coverage in a subset")
    results = {}
    baseline = []
    for m, src in zip(METHODS[:3], (plain["plain"], serial, gen), strict=True):
        r = grade(src["beam"], target, known, m)
        results[m] = combine(r)
        if m == "plain":
            baseline = r
        else:
            results["plain_" + m] = combine(baseline + r)
    for k in ("exact", "runs", "count", "valid"):
        if (
            conn["selected"][k] != results["plain"]["best"][k]
            or conn["beam"][k] != results["plain"]["pool"][k]
        ):
            raise ValueError("Changed Plain baseline")
    if results["connected"]["pool"]["exact"] and reach["width"] > 4:
        raise ValueError("Unwitnessed recombination")
    return {
        "unseen": conn["unseen"],
        "new": conn["new"],
        "novel_runs": not capacity["runs"]["seen"],
        "reachable": int(reach["width"] <= 4),
        "whole": int(not reach["width"]),
        "results": results,
    }


def report(rows):
    table = []
    pairs = []
    for tag, rs in (
        ("all", rows),
        ("unseen", [r for r in rows if r["unseen"]]),
        ("runs", [r for r in rows if r["novel_runs"]]),
        ("output", [r for r in rows if r["new"]]),
    ):
        if not rs:
            continue
        for method in METHODS:
            z = [r["results"][method] for r in rs]
            table.append(
                {
                    "support": tag,
                    "n": len(rs),
                    "method": method,
                    "reachable": sum(r["reachable"] for r in rs),
                    "whole": sum(r["whole"] for r in rs),
                    "paths": sum(r["size"] for r in z),
                    "new": sum(r["new"] for r in z),
                    **{
                        flag + "_" + m: sum(r[flag][m] for r in z)
                        for flag in ("best", "eight", "pool")
                        for m in FIELDS
                    },
                }
            )
        for a, b in (
            ("connected", "serial"),
            ("plain_connected", "plain"),
            ("plain_connected", "plain_serial"),
        ):
            for mode in ("best", "eight", "pool"):
                for metric in ("exact", "runs"):
                    d = [
                        r["results"][a][mode][metric] - r["results"][b][mode][metric]
                        for r in rs
                    ]
                    pairs.append(
                        {
                            "support": tag,
                            "method": a,
                            "base": b,
                            "mode": mode,
                            "metric": metric,
                            "n": len(rs),
                            "gain": d.count(1),
                            "loss": d.count(-1),
                            "delta": sum(d),
                        }
                    )
    return {"proposals.csv": table, "moves.csv": pairs}


def run(paired, refs, inventory, roots, out, first):
    im, store = catalog(inventory, "all")
    cfg, locks = zip(
        *(
            inputs(
                d, "first" if first and k == "propose_connected_panels" else "all", k
            )
            for d, k in zip(roots, NAMES, strict=True)
        ),
        strict=True,
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or cfg[1]["refs"] != digest(refs)
        or cfg[1]["paired"] != digest(paired / "paired.json")
        or im["training"] != cfg[3]["train"]
        or cfg[4]["inputs"]
        != [digest(d / "all/done.json") for d in (inventory, roots[1])]
        or cfg[3]["input"] != digest(roots[2] / "all/done.json")
    ):
        raise ValueError("Unpaired benchmark")
    db = store["exact"]
    known = library_keys(db)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **im["helpers"],
                **signature(
                    (
                        *NAMES,
                        "audit_connected_capacity",
                        "index_connected_panels",
                        "score_coupled_images",
                    )
                ),
            },
            "inputs": [digest(d / "protocol.json") for d in roots],
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "score_connected_panels")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        seq = [checked(d, h, i) for d, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if (
            seq[1]["input"][0] != hh[0]
            or seq[3]["input"] != hh[2]
            or seq[4]["input"] != hh[1]
        ):
            raise ValueError("Wrong prediction")
        graph = structure(json.loads(ref["geometry_text"]))
        row = {"source": stamp, "input": hh, "rank": i, **assess(graph, seq, db, known)}
        record_json(out / f, json.loads(json.dumps(row)))
        files[f] = digest(out / f)
        if not first and i <= 8 and files[f] != pilot[f]:
            raise ValueError("Changed pilot")
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "inventory"):
        ap.add_argument(k, type=Path)
    ap.add_argument("roots", type=Path, nargs=len(NAMES))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
