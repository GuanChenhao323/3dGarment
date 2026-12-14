"""Evaluate sealed component indices, reusing identical independent evaluations."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from choose_garment_modes import METHODS, NAMES, select, solution
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_contact_tables import kind
from grade_direct_control import aggregate
from grade_garment_modes import METRICS, groups
from grade_port_stream import FIELDS, RULES, evaluate
from intervene_contact_amount import pattern
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

COMPARE = ("learned", "shared", *METHODS)


def assess(job):
    d, g, u, v, p, ref, stamp, hashes = job
    e = d["entry"]
    valid = e["status"] == "ok"
    scores = dict(v["scores"])
    all_scores = {}
    details = {}
    cache = {}
    trace = {}
    if valid:
        z = u["pred"]["shared"]
        if select(z["prior"], p["stats"]) != p["picks"]:
            raise ValueError("Changed selection")
        anchor = g["proof"][e["owners"]["learned"]]["initial"]["ops"]
    truth = None
    for m in COMPARE:
        if not valid:
            all_scores[m] = scores["learned"]
            details[m] = {
                k: 0
                for k in (
                    "switched",
                    "matched_fixed",
                    "post",
                    "other",
                    "other_post",
                    "invariant_clean",
                    "invariant_bad",
                )
            }
            continue
        name = NAMES[p["picks"][m]] if m in METHODS else m
        owner = u["owners"].get(name, name)
        switched = int(owner != u["owners"]["shared"])
        if owner not in cache:
            draft, step = (
                solution(e, u, name)
                if name in u["owners"]
                else (e["drafts"][e["owners"][name]], e["steps"][e["owners"][name]])
            )
            if owner not in scores:
                if truth is None:
                    truth = reference(ref)
                target = contour_key(*structure(json.loads(ref["geometry_text"])))
                fresh, proof = evaluate(
                    ref,
                    target,
                    truth,
                    {"drawing": draft, "solutions": dict.fromkeys(RULES, step)},
                    g["signed"],
                )
                scores[owner] = fresh[RULES[0]]
                trace[owner] = {"initial": proof["initial"], "post": proof[RULES[0]]}
            q = (
                restore(pattern(draft), **step["step"])
                if step["status"] == "ok"
                else None
            )
            ok = [q is not None and residual(q, t) <= 3 for t in anchor]
            ids = [j for j, t in enumerate(anchor) if kind(t) == "other_gather"]
            cache[owner] = {
                "switched": switched,
                "matched_fixed": len(anchor),
                "post": sum(ok),
                "other": len(ids),
                "other_post": sum(ok[j] for j in ids),
            }
        clean = v["fixed"][name] if v["unique"] else {"clean": 0, "bad": 0}
        details[m] = dict(
            **cache[owner], invariant_clean=clean["clean"], invariant_bad=clean["bad"]
        )
        all_scores[m] = scores[owner]
    return {
        "rank": d["rank"],
        "source": stamp,
        "inputs": hashes,
        "design": g["design"],
        "support": g["support"],
        "gathers": g["gathers"],
        "signed": g["signed"],
        "unique": v["unique"],
        "scores": all_scores,
        "detail": details,
        "trace": trace,
    }


def tables(rows):
    totals = []
    paired = []
    for tag, seq in groups(rows):
        if not seq:
            continue
        for m in COMPARE:
            data = aggregate([r["scores"][m] for r in seq], FIELDS)
            more = {k: sum(r["detail"][m][k] for r in seq) for k in seq[0]["detail"][m]}
            totals.append(dict(support=tag, n=len(seq), method=m, **data, **more))
        for other in ("shared", "learned", "role", "sum"):
            keys = (*METRICS, "post", "other_post")
            scores = [
                {m: {**r["scores"][m], **r["detail"][m]} for m in ("log", other)}
                for r in seq
            ]
            diff = np.array(
                [
                    [
                        (v["log"][k] - v[other][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in keys
                    ]
                    for v in scores
                ]
            )
            for k, z, ci in zip(keys, diff.T, interval(diff), strict=True):
                paired.append(effect(tag, "log", other, k, z, ci))
    return {"results.csv": totals, "contrasts.csv": paired}


def run(paired, refs, draw, grade, pred, audit, picks, out, first, workers):
    roots = (draw, grade, pred, audit, picks)
    src = [read(v / "all/done.json") for v in roots]
    meta = [read(v / "protocol.json") for v in roots]
    hashes = [digest(v / "all/done.json") for v in roots]
    for d, m, s in zip(roots, meta, src, strict=True):
        if m["helpers"] != signature(m["helpers"]) or s["source"] != digest(
            d / "protocol.json"
        ):
            raise ValueError("Changed sources")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not 1 <= workers <= 3
        or meta[0]["paired"] != digest(paired / "paired.json")
        or meta[1]["refs"] != digest(refs)
        or meta[3]["sources"][:3] != hashes[:3]
        or meta[4]["sources"] != [hashes[0], hashes[2]]
    ):
        raise ValueError("Wrong cohort")
    cases = cohort(paired, refs)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes,
            "helpers": signature(
                (
                    "choose_garment_modes",
                    "grade_garment_modes",
                    "grade_port_stream",
                    "grade_contact_tables",
                    "summarize_visual_mates",
                    "score_joint_runs",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot drift")
    jobs = []
    files = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        items = [checked(v, s["files"], i) for v, s in zip(roots, src, strict=True)]
        h = [s["files"][name] for s in src]
        if (
            not items[1]["design"] == items[3]["design"] == cases[i - 1]["design_id"]
            or items[3]["inputs"][:3] != h[:3]
            or items[4]["inputs"] != [h[0], h[2]]
        ):
            raise ValueError("Unpaired plan")
        if not first and i <= 120:
            if checked(out, pilot["files"], i)["inputs"] != h:
                raise ValueError("Input drift")
            files[name] = pilot["files"][name]
        else:
            jobs.append((*items, cases[i - 1], stamp, h))
    torch.set_num_threads(1)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("fork")
    ) as pool:
        for r in pool.map(assess, jobs):
            name = f"case_{r['rank']:03d}.json"
            record_json(out / name, json.loads(compact(r)))
            files[name] = digest(out / name)
            if r["rank"] % 8 == 0:
                print(r["rank"], flush=True)
    finish(
        out, "first" if first else "all", files, tables([read(out / k) for k in files])
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "grade", "pred", "audit", "picks", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    run(**vars(ap.parse_args()))
