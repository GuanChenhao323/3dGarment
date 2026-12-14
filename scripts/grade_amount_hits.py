"""Independent rematching, pinned nonmodal measurements and invariant structure checks."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from draw_amount_hits import ARMS
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_amount_quantiles import pinned, stages, transitions
from grade_contact_tables import kind
from grade_direct_control import aggregate
from grade_garment_modes import METRICS, groups, unique_score
from grade_port_stream import FIELDS, RULES, evaluate
from intervene_contact_amount import pattern, policy_ok
from intervene_signed_ratios import movement
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_joint_runs import effect
from score_stitch_program import reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact

BASE = "learned"
PAIRS = (
    ("cells_hit", "cells_law"),
    ("cells_hit", "edge_hit"),
    ("cells_hit", "shift_hit"),
    ("cells_hit", BASE),
    ("edge_hit", "edge_law"),
    ("cells_law", "edge_law"),
    ("cells_law", "shift_law"),
    ("cells_law", BASE),
    ("edge_law", BASE),
)


def measurements(addresses, codes, p, q):
    m = stages(addresses, codes, p, q)
    errors = []
    for (j, _, op, d), ok in zip(addresses, m["role"], strict=True):
        if ok:
            errors.append(d * abs(1 / codes[j][2] - 1 / op[3]))
    if sum(v <= 3 for v in errors) != sum(m["request"]):
        raise ValueError("Request mismatch")
    m["errors"] = errors
    return m


def numbers(row, m):
    obs = row["stages"][m]
    return dict(
        **row["scores"][m],
        request=sum(obs["request"]),
        closed=sum(obs["closed"]),
        projected=sum(obs["projected"]),
        correct_post=sum(
            a * b for a, b in zip(obs["role"], obs["projected"], strict=True)
        ),
    )


def assess(job):
    d, g, u, b, ref, stamp, h = job
    e = d["entry"]
    if e["status"] != u["status"] or u["rank"] != d["rank"]:
        raise ValueError("Unpaired rollout")
    unique = b["signed"] and b["gathers"] == "other" and not b["ambiguous"]
    row = {
        "rank": d["rank"],
        "design": g["design"],
        "inputs": h,
        "source": stamp,
        "unique": int(unique),
        "support": g["support"],
        "gathers": g["gathers"],
        "signed": g["signed"],
    }
    if e["status"] != "ok":
        if unique or not g["scores"][BASE]["generation_rejected"]:
            raise ValueError("Unaccounted failure")
        return dict(
            **row,
            scores=dict.fromkeys(ARMS, g["scores"][BASE]),
            fixed={},
            stages=dict.fromkeys(ARMS, measurements([], [], None, None)),
            owners={},
            proof={},
        )
    truth = reference(ref)
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    addresses = pinned(e, g, truth)
    scores = {BASE: g["scores"][BASE]}
    key = e["owners"][BASE]
    base = e["rules"][BASE]
    variants = {
        BASE: {"draft": e["drafts"][key], "step": e["steps"][key], "codes": base},
        **u["entries"],
    }
    proof = {}
    masks = {}
    fixed = {}
    owners = u["owners"]
    if set(owners.values()) != set(variants) or owners[BASE] != BASE:
        raise ValueError("Wrong aliases")
    for name, v in variants.items():
        draft, step = v["draft"], v["step"]
        if not policy_ok(base, v["codes"]) or (
            draft["status"] == "ok"
            and draft["geometry"]["stitches"] != e["raw"]["geometry"]["stitches"]
        ):
            raise ValueError("Changed role or address")
        if name != BASE:
            fresh, tr = evaluate(
                ref,
                target,
                truth,
                {"drawing": draft, "solutions": dict.fromkeys(RULES, step)},
                g["signed"],
            )
            scores[name] = fresh[RULES[0]]
            proof[name] = {"initial": tr["initial"], "post": tr[RULES[0]]}
        p = pattern(draft) if draft["status"] == "ok" else None
        q = restore(p, **step["step"]) if step["status"] == "ok" else None
        if q is not None and movement(p, q) > 10.00001:
            raise ValueError("Exceeded movement cap")
        masks[name] = measurements(addresses, v["codes"], p, q)
        if unique:
            fixed[name] = unique_score(draft, step, b["ops"])
            fixed[name]["hits"] = sum(
                q is not None and residual(q, t) <= 3
                for t in b["ops"]
                if kind(t) == "other_gather"
            )

    def alias(x):
        return {m: x[owners[m]] for m in ARMS}

    return dict(
        **row,
        scores=alias(scores),
        stages=alias(masks),
        fixed=alias(fixed) if unique else {},
        owners=owners,
        proof=proof,
    )


def tables(rows):
    totals = []
    paired = []
    fixed = []
    for tag, seq in groups(rows):
        if not seq:
            continue
        data = {m: [numbers(r, m) for r in seq] for m in ARMS}
        for m in ARMS:
            v = aggregate(data[m], FIELDS)
            a = transitions(seq, m)
            errors = [e for r in seq for e in r["stages"][m]["errors"]]
            totals.append(
                dict(
                    support=tag,
                    n=len(seq),
                    method=m,
                    **v,
                    **a,
                    mae_um=round(1000 * np.mean(errors)) if errors else "",
                    correct_post=sum(r["correct_post"] for r in data[m]),
                    switched=sum(r["owners"].get(m, BASE) != BASE for r in seq),
                )
            )
        for a, c in PAIRS:
            metrics = (*METRICS, "request", "correct_post", "projected", "strict")
            z = np.array(
                [
                    [
                        (x[k] - y[k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in metrics
                    ]
                    for x, y in zip(data[a], data[c], strict=True)
                ]
            )
            for k, col, limits in zip(metrics, z.T, interval(z), strict=True):
                paired.append(effect(tag, a, c, k, col, limits))
    special = [v for v in rows if v["unique"]]
    if special:
        for m in ARMS:
            fixed.append(
                dict(
                    method=m,
                    n=len(special),
                    **{
                        k: sum(v["fixed"][m][k] for v in special)
                        for k in ("bad", "directed", "clean", "hits")
                    },
                )
            )
    result = {"results.csv": totals, "paired.csv": paired}
    if fixed:
        result["invariant.csv"] = fixed
    return result


def run(paired, refs, draw, grade, pred, bounds, out, first, workers):
    torch.set_num_threads(1)
    roots = (draw, grade, pred, bounds)
    src = [read(d / "all/done.json") for d in roots]
    meta = [read(d / "protocol.json") for d in roots]
    hashes = [digest(d / "all/done.json") for d in roots]
    for d, m, s in zip(roots, meta, src, strict=True):
        if m["helpers"] != signature(m["helpers"]) or s["source"] != digest(
            d / "protocol.json"
        ):
            raise ValueError("Stale inputs")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not 1 <= workers <= 4
        or meta[0]["paired"] != digest(paired / "paired.json")
        or meta[1]["refs"] != digest(refs)
        or not meta[1]["source"] == meta[2]["source"] == hashes[0]
        or meta[3]["sources"][:2] != hashes[:2]
    ):
        raise ValueError("Different cohort")
    cases = cohort(paired, refs)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes,
            "helpers": signature(
                (
                    "grade_amount_quantiles",
                    "draw_amount_hits",
                    "train_amount_hits",
                    "grade_garment_modes",
                    "intervene_signed_ratios",
                    "intervene_contact_amount",
                    "grade_contact_tables",
                    "grade_port_stream",
                    "score_stitch_vertex",
                    "run_free_boundary",
                    "verify_order_replays",
                    "grade_direct_control",
                    "score_joint_runs",
                    "summarize_visual_mates",
                    "free_boundary_lengths",
                    "bound_contour_orbits",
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
        d, g, u, b = [
            checked(root, s["files"], i) for root, s in zip(roots, src, strict=True)
        ]
        h = [s["files"][name] for s in src]
        if (
            not g["input"] == u["input"] == h[0]
            or not b["design"] == g["design"] == cases[i - 1]["design_id"]
            or g["signed"] != b["signed"]
        ):
            raise ValueError("Design drift")
        if not first and i <= 120:
            if checked(out, pilot["files"], i)["inputs"] != h:
                raise ValueError("Pilot drift")
            files[name] = pilot["files"][name]
        else:
            jobs.append((d, g, u, b, cases[i - 1], stamp, h))
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("fork")
    ) as pool:
        for row in pool.map(assess, jobs):
            name = f"case_{row['rank']:03d}.json"
            record_json(out / name, json.loads(compact(row)))
            files[name] = digest(out / name)
            if row["rank"] % 8 == 0:
                print(row["rank"], flush=True)
    rows = [read(out / name) for name in files]
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "grade", "pred", "bounds", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    run(**vars(ap.parse_args()))
