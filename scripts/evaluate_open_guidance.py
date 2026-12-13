"""Inspect the fixed Open choice on all 93 unseen nonmodal inputs, without reselection."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_exposed_vectors import setup
from draw_live_address import selected
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from grade_completed_pairs import unpack_one
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RAW, RULES, evaluate
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact

CTX = None
METHODS = ("teacher", "exposed")


@torch.no_grad()
def draw(i, block):
    net, x, cls, layer, old, new = CTX
    t = selected(block)
    img = x[i - 1 : i]
    raw = render_choice(net, img, cls, layer, t, i, 1.1)
    rules = raw["rules"].get("independent", [])
    result = {}
    for m, vec in zip(METHODS, (old, new), strict=True):
        ds = proposals(net, img, t, vec, cls, raw["drawing"], rules)
        d = ds["late"]["drawing"]
        solution = solve(d, {"independent": rules})["independent"]
        result[m] = {"drawing": d, "solutions": dict.fromkeys(RULES, solution)}
    return result, rules


def worker(task):
    f, meta, block, ref, exact = task
    d, rules = draw(meta["rank"], block)
    truth = reference(ref)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    scores = {}
    proof = {}
    for m in METHODS:
        r, tr = evaluate(ref, target, truth, d[m], exact)
        scores[m] = unpack_one(r, "program")
        proof[m] = tr
    record_json(
        f,
        json.loads(
            compact(
                {**meta, "scores": scores, "draw": d, "proof": proof, "rules": rules}
            )
        ),
    )
    return f.name, digest(f), scores


def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior,
    trained,
    pred,
    paths,
    paired,
    refs,
    out,
    first,
    workers,
):
    global CTX
    CTX = setup(features, data, serial, plain, relations, fit, prior, trained)
    pm, pf = inputs(pred, "all", "guide_openings")
    sm, sf = inputs(paths, "all", "score_guided_openings")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or sm["refs"] != digest(refs)
        or sm["pred"] != digest(pred / "protocol.json")
    ):
        raise ValueError("Changed archive")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **pm["helpers"],
                **sm["helpers"],
                **signature(
                    (
                        "guide_openings",
                        "score_guided_openings",
                        "train_exposed_vectors",
                        "draw_exposed_vectors",
                        "draw_panel_vectors",
                        "draw_prefix_beam",
                        "grade_port_stream",
                        "grade_completed_pairs",
                        "predict_receiver",
                        "free_boundary_lengths",
                    )
                ),
            },
            "fit": digest(trained / "done.json"),
            "pred": digest(pred / "all/done.json"),
            "paths": digest(paths / "all/done.json"),
            "paired": digest(paired / "paired.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    tasks = []
    for i, ref in enumerate(cohort(paired, refs), 1):
        row = checked(paths, sf, i)
        if not row["unseen"] or row["population"] != "other":
            continue
        f = out / f"case_{i:03d}.json"
        p = checked(pred, pf, i)
        if row["input"] != pf[f.name]:
            raise ValueError("Wrong predictions")
        tasks.append(
            (
                f,
                {"rank": i, "source": stamp, "pred": pf[f.name], "path": sf[f.name]},
                p["open"],
                ref,
                row["open"]["mean"]["exact"],
            )
        )
    if len(tasks) != 93:
        raise ValueError("Wrong cohort")
    files = {}
    rows = []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("fork")
    ) as pool:
        for k, v, r in pool.map(worker, tasks[:8] if first else tasks):
            files[k] = v
            rows.append(r)
            if len(rows) % 10 == 0:
                print(len(rows), flush=True)
    table = []
    for m in METHODS:
        seq = [r[m] for r in rows]
        raw = aggregate([{k: v["raw_" + k] for k in RAW} for v in seq], RAW)
        table.append(
            {
                "support": "unseen_other",
                "method": m,
                "n": len(rows),
                **{"raw_" + k: v for k, v in raw.items()},
                **aggregate(seq, FIELDS),
            }
        )
    finish(out, "first" if first else "all", files, {"summary.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "trained",
        "pred",
        "paths",
        "paired",
        "refs",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, choices=(1, 2), default=1)
    run(**vars(ap.parse_args()))
