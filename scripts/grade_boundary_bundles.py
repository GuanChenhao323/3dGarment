"""Measure target support and pairing from sealed image-only bundle predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from boundary_bundles import encode
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_joint_runs import effect
from score_prefix_beam import METRICS, compare
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

from sewable.gen.train import target_of

STRATA = ("all", "unseen", "new_graph")
METHODS = ("independent", "fixed", "joint", "aligned_geometry", "aligned_program")
STATS = METRICS


def tables(rows):
    scores = []
    pairs = []
    for tag in STRATA:
        g = [r for r in rows if tag in r["tags"]]
        if not g:
            continue
        for m in METHODS:
            v = {k: sum(r["results"][m][k] for r in g) for k in STATS}
            cap = {k: sum(r["capacity"][k] for r in g) for k in g[0]["capacity"]}
            scores.append(dict(support=tag, method=m, n=len(g), **v, **cap))
            if m == "joint":
                continue
            z = np.array(
                [
                    [r["results"]["joint"][k] - r["results"][m][k] for k in STATS]
                    for r in g
                ]
            )
            for k, col, ci in zip(STATS, z.T, interval(z), strict=True):
                pairs.append(effect(tag, "joint", m, k, col, ci))
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(paired, refs, fit, decoded, prior, out, first):
    part = "first" if first else "all"
    dm, df = inputs(decoded, part, "decode_boundary_bundles")
    pm, pf = inputs(prior, "all", "grade_aligned_quotas")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and dm["paired"] == digest(paired / "paired.json")
        and dm["fit"] == digest(fit / "all/done.json")
        and pm["refs"] == digest(refs)
    ):
        raise ValueError("Study mismatch")
    m = read(fit / "all/done.json")
    vocab = {tuple(k): s for k, s in zip(m["keys"], m["vocab"], strict=True)}
    truth = cohort(paired, refs)
    items = list(records(paired / "geometry.val.jsonl"))
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "boundary_bundles",
                    "score_prefix_beam",
                    "score_anonymous_beam",
                    "score_coupled_images",
                    "draw_port_stream",
                    "stitch_topology",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
            "decoded": digest(decoded / "protocol.json"),
            "prior": digest(prior / "all/done.json"),
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_boundary_bundles")[1]
    files = {}
    rows = []
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        r = checked(decoded, df, i)
        p = checked(prior, pf, i)
        item = items[i - 1]
        if item["garment_id"] != truth[i - 1]["garment_id"]:
            raise ValueError("Wrong order")
        obj = json.loads(target_of(item))
        target = structure(json.loads(truth[i - 1]["geometry_text"]))
        if not compare(structure(obj), target)["exact"]:
            raise ValueError("Inconsistent reference")
        masks = encode(obj)
        missing = {
            len(k)
            for k, v in masks.items()
            if json.loads(json.dumps(v)) not in vocab.get(k, [])
        }
        cap = {
            "masks_supported": int(1 not in missing),
            "bundles_supported": int(2 not in missing),
            "supported": int(not missing),
        }
        results = {}
        for k, v in r["plans"].items():
            acts = v.get("actions")
            results[k] = compare(shape(acts) if acts else None, target)
        for arm in ("geometry", "program"):
            a = p["results"]["aligned"][arm]["joint"]
            results["aligned_" + arm] = {k: a[k] for k in STATS}
        if set(results) != set(METHODS):
            raise ValueError("Missing methods")
        row = {
            "rank": i,
            "source": stamp,
            "input": df[name],
            "baseline": pf[name],
            "tags": p["tags"],
            "results": results,
            "capacity": cap,
        }
        if pilot and i <= 120 and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        rows.append(row)
        files[name] = digest(out / name)
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "fit", "decoded", "prior", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
