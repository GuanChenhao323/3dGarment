"""Audit blind shortlist coverage after sealing the image-only proposal files."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from index_connected_panels import catalog
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_connected_panels import library_keys
from score_coupled_images import cohort
from screen_connected_panels import MODES
from seam_fragments import signature
from stitch_topology import contour_key, structure

NAMES = (
    "propose_connected_panels",
    "score_connected_panels",
    "screen_connected_panels",
)


def assess(graph, original, score, pred, known):
    exact = contour_key(*graph)
    runs = contour_key(*graph, True)
    if (exact not in known) != bool(score["unseen"]):
        raise ValueError("Different training support")
    results = {}
    for m in MODES:
        row = pred[m]
        hits = []
        matches = []
        seen = set()
        for k, x in enumerate(row["beam"]):
            g = shape(x["actions"])
            key = contour_key(*g)
            if (
                key in known
                or key in seen
                or x["host"] == x["donor"]
                or not {x["host"], x["donor"]} <= set(original["retrieved"])
            ):
                raise ValueError("Ineligible proposal")
            seen.add(key)
            if key == exact:
                hits.append(k)
            if contour_key(*g, True) == runs:
                matches.append(k)
        if (
            len(seen) > 64
            or row["visited"] > pred["pairs"]
            or (hits and not score["reachable"])
        ):
            raise ValueError("Bad search accounting")
        results[m] = {
            "size": len(seen),
            "visited": row["visited"],
            "exact": int(bool(hits)),
            "runs": int(bool(matches)),
            "hits": hits,
            "matches": matches,
        }
    if results["novel"]["size"] != results["mask"]["size"]:
        raise ValueError("Mismatched budget")
    for m in ("plain", "serial", "connected"):
        x = score["results"][m]
        results[m] = {
            "size": x["size"],
            "visited": 0,
            **{k: x["pool"][k] for k in ("exact", "runs")},
        }
    return {
        "results": results,
        "pairs": pred["pairs"],
        "unseen": score["unseen"],
        "novel_runs": score["novel_runs"],
    }


def report(rows):
    out = []
    for tag, key in (("all", None), ("unseen", "unseen"), ("runs", "novel_runs")):
        group = [r for r in rows if not key or r[key]]
        if not group:
            continue
        for m in ("plain", "serial", "connected", *MODES):
            stats = [r["results"] for r in group]
            row = {
                "support": tag,
                "method": m,
                "n": len(group),
                "paths": sum(r[m]["size"] for r in stats),
                "pairs": sum(r["pairs"] for r in group) if m in MODES else 0,
                "visited": sum(r[m]["visited"] for r in stats),
            }
            for metric in ("exact", "runs"):

                def hits(method, k=metric, stats=stats):
                    return {i for i, r in enumerate(stats) if r[method][k]}

                direct = hits(m)
                both = hits("plain") | direct
                control = hits("plain") | hits("serial")
                row.update(
                    {
                        metric: len(direct),
                        "merged_" + metric: len(both),
                        "gain_" + metric: len(both - control),
                        "loss_" + metric: len(control - both),
                    }
                )
            out.append(row)
    return {"proposals.csv": out}


def run(paired, refs, inventory, roots, out, first):
    meta, locks = zip(
        *(
            inputs(p, "first" if first and j == 2 else "all", k)
            for j, (p, k) in enumerate(zip(roots, NAMES, strict=True))
        ),
        strict=True,
    )
    im, db = catalog(inventory, "all")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or im["training"] != meta[0]["train"]
        or meta[0]["paired"] != digest(paired / "paired.json")
        or meta[1]["inputs"][3] != digest(roots[0] / "protocol.json")
        or meta[1]["refs"] != digest(refs)
        or meta[2]["input"] != digest(roots[0] / "all/done.json")
    ):
        raise ValueError("Unpaired sources")
    known = library_keys(db["exact"])
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "refs": digest(refs),
            "helpers": {**meta[2]["helpers"], **meta[1]["helpers"], **signature(NAMES)},
            "inputs": [digest(p / "all/done.json") for p in (inventory, *roots[:2])]
            + [digest(roots[2] / "protocol.json")],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "score_screened_panels")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        seq = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hh = [h[f] for h in locks]
        if seq[1]["input"][3] != hh[0] or seq[2]["input"] != hh[0]:
            raise ValueError("Unpaired proposals")
        graph = structure(json.loads(ref["geometry_text"]))
        row = {"source": stamp, "rank": i, "input": hh, **assess(graph, *seq, known)}
        record_json(out / f, row)
        files[f] = digest(out / f)
        if not first and i <= 8 and pilot[f] != files[f]:
            raise ValueError("Pilot changed")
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
